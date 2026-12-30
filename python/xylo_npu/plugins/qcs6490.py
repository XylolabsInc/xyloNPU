# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

"""QCS6490 DragonWing export validation, mock and board sessions."""

import hashlib
import math
import os
import re
import shutil
import signal
import socket
from collections.abc import Callable
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from subprocess import Popen, TimeoutExpired
from tempfile import TemporaryDirectory
from typing import Literal

from .. import exports
from ..api import Budget, Files, Messages, Plugin, Prompt, TextStream, single_user
from .mock import EOS, ExportText, MockSession
from .qcs6490_worker import (
    AUDIO_LIMITS,
    IMAGE_LIMITS,
    IMAGE_REQUIRED,
    encode_line,
    read_line,
    token_ids,
)

FILES = Files(
    (
        "manifest.json",
        "MANIFEST",
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
        "special_tokens_map.json",
    )
)
HTP_ARCH = 68
# The runner splits AR1 shards and the LM head over several FastRPC sessions above this.
SINGLE_PD_MB = 1750
SINGLE_PD_MIB = SINGLE_PD_MB  # Historical name for the runner threshold.
REPLY = "mock qcs6490"


@dataclass(frozen=True)
class Shard:
    layer_start: int
    layers: int
    contexts: dict[str, str]


@dataclass(frozen=True)
class QnnLayout:
    """The parts of `manifest.json` that `QnnHtpLLM` reads before it opens a session."""

    model: str
    ctx: int
    past_len: int
    ar_prefill: int
    layers: int
    loops: int
    kv_heads: int
    head_dim: int
    kv_bytes: int
    eos: tuple[int, ...]
    shards: tuple[Shard, ...]
    head: tuple[str, ...]
    head_bins: tuple[str, ...]
    ar1_mb: float
    shared_context: bool

    @classmethod
    def parse(cls, m: dict) -> QnnLayout:
        def need(key):
            value = m.get(key)
            if type(value) is not int or value <= 0:
                raise ValueError(f"manifest.json needs a positive integer {key}")
            return value

        def filename(name, suffix):
            if not exports.relative(name).endswith(suffix):
                raise ValueError(f"expected a {suffix} artifact, got {name!r}")
            return name

        if need("htp_arch") != HTP_ARCH:
            raise ValueError("manifest.json does not target HTP v68")
        ctx, ar = need("ctx_len"), need("ar_prefill")
        past_len = m.get("past_len", ctx - 1)
        if type(past_len) is not int or ctx % ar or not 0 < past_len < ctx:
            raise ValueError("ctx_len must be a multiple of ar_prefill above past_len")
        if m.get("kv_dtype") not in ("uint8", "uint16"):
            raise ValueError("kv_dtype must be uint8 or uint16")
        eos = m.get("eos_token_id")
        eos = tuple(eos) if isinstance(eos, list) else (eos,)
        if not eos or any(type(t) is not int or not 0 <= t < 2**32 for t in eos):
            raise ValueError("eos_token_id must be an ID or a list of IDs")
        layers = need("num_layers")
        shards, start = [], 0
        if not isinstance(m.get("shards"), list) or not m["shards"]:
            raise ValueError("manifest.json needs a shards array")
        for s in m["shards"]:
            if (
                not isinstance(s, dict)
                or type(s.get("layer_start")) is not int
                or s["layer_start"] != start
                or type(s.get("num_layers")) is not int
                or s["num_layers"] < 1
            ):
                raise ValueError("shards must cover the layers in order")
            contexts = {}
            for tag in ("ar1", f"ar{ar}"):
                contexts[f"ctx_{tag}"] = filename(s.get(f"ctx_{tag}"), ".onnx")
                contexts[f"bin_{tag}"] = filename(
                    s.get(f"bin_{tag}", s.get("bin_shared")), ".bin"
                )
            shards.append(Shard(start, s["num_layers"], contexts))
            start += s["num_layers"]
        if not shards or start != layers:
            raise ValueError("shards must cover every layer")
        parts = m.get(
            "lm_head_parts",
            [{"ctx": m.get("lm_head_ctx"), "bin": m.get("lm_head_bin")}],
        )
        if (
            not isinstance(parts, list)
            or not parts
            or not all(isinstance(p, dict) for p in parts)
        ):
            raise ValueError("manifest.json needs nonempty lm_head_parts")
        head = tuple(filename(p.get("ctx"), ".onnx") for p in parts)
        head_bins = tuple(
            filename(p.get("bin") or ctx.removesuffix(".onnx") + "_qnn.bin", ".bin")
            for p, ctx in zip(parts, head, strict=True)
        )
        mb = m.get("total_ar1_bin_mb")
        if type(mb) not in (int, float) or not 0 < mb < 2**64 / 1_000_000:
            raise ValueError("invalid total_ar1_bin_mb")
        if type(m.get("shared_context", False)) is not bool:
            raise ValueError("shared_context must be a boolean")
        return cls(
            model=str(m.get("model", "")),
            ctx=ctx,
            past_len=past_len,
            ar_prefill=ar,
            layers=layers,
            loops=need("num_loops") if "num_loops" in m else 1,
            kv_heads=need("num_key_value_heads"),
            head_dim=need("head_dim"),
            kv_bytes=2 if m["kv_dtype"] == "uint16" else 1,
            eos=eos,
            shards=tuple(shards),
            head=head,
            head_bins=head_bins,
            ar1_mb=mb,
            shared_context=bool(m.get("shared_context", False)),
        )

    def artifacts(self) -> set[str]:
        return {
            *self.head,
            *self.head_bins,
            *(p for s in self.shards for p in s.contexts.values()),
        }

    def budget(self, table: exports.Digests | None = None) -> Budget:
        """AR1 shards with the head, the decode residency, against one FastRPC session.
        The KV ring is `[1, kv_heads, past_len, head_dim]` per layer, loop, K and V."""
        kv = (
            self.loops * self.layers * 2 * self.kv_heads * self.past_len * self.head_dim
        )
        # The exporter reports decimal MB rounded to two places. Use the exact
        # byte counts where available, including every split LM head part.
        weights = round(self.ar1_mb * 1_000_000)
        if table:
            bins = {*self.head_bins, *(s.contexts["bin_ar1"] for s in self.shards)}
            weights = max(weights, sum(table[p][1] or 0 for p in bins))
        return Budget(SINGLE_PD_MB * 1_000_000, weights, kv * self.kv_bytes, 0)


FIXTURE = {
    "model": "fixture/tiny",
    "arch": "llama",
    "htp_arch": HTP_ARCH,
    "ctx_len": 4096,
    "ar_prefill": 64,
    "num_layers": 2,
    "num_key_value_heads": 1,
    "head_dim": 8,
    "kv_dtype": "uint8",
    "eos_token_id": [EOS],
    "shards": [
        {
            "layer_start": 0,
            "num_layers": 2,
            "ctx_ar1": "shard0_ar1_ctx.onnx",
            "bin_ar1": "shard0_ar1_ctx_qnn.bin",
            "ctx_ar64": "shard0_ar64_ctx.onnx",
            "bin_ar64": "shard0_ar64_ctx_qnn.bin",
        }
    ],
    "lm_head_ctx": "lm_head_ctx.onnx",
    "total_ar1_bin_mb": 0.01,
}


def inspect_export(repo: str, local: Path, full: bool) -> dict:
    table = exports.digests(local, repo)
    exports.verify(local, ["manifest.json"], table)
    layout = QnnLayout.parse(exports.read_object(local, "manifest.json"))
    required = layout.artifacts()
    if "qnn_multipd.py" in table or (local / "qnn_multipd.py").exists():
        required.add("qnn_multipd.py")
    for name in sorted(required):
        if name not in table:
            raise ValueError(f"{name} is not listed in the QNN manifest")
    # The mock fetches only metadata. Once contexts are supplied, require every
    # referenced ONNX and binary so that partial snapshots fail explicitly.
    contexts = full or any((local / p).is_file() for p in layout.artifacts())
    if contexts:
        exports.verify(local, sorted(required), table)
    selected = [
        p
        for p in FILES.allow
        if p not in ("manifest.json", "MANIFEST") and (local / p).is_file()
    ]
    exports.verify(local, selected, table)
    return {
        "format": "qnn",
        "shards": len(layout.shards),
        "heads": len(layout.head),
        "qnn_multipd": "qnn_multipd.py" in required,
        "contexts_verified": contexts,
        "budget": layout.budget(table)._asdict(),
    }


class MockQnnRunner:
    """`QnnHtpLLM.generate` with scripted IDs in place of the shard and head outputs."""

    def __init__(self, layout: QnnLayout, script: list[int]):
        self.layout, self.script = layout, script
        self.calls = {"ar_prefill": 0, "ar1": 0, "head": 0}

    def generate(self, prompt: list[int], max_new: int, stops: set[int]) -> dict:
        n, lay = len(prompt), self.layout
        if not 0 < n <= lay.ctx:
            raise ValueError(f"prompt length {n} is outside [1, {lay.ctx}]")
        chunks = math.ceil(n / lay.ar_prefill)
        self.calls["ar_prefill"] += chunks * len(lay.shards) * lay.loops
        self.calls["head"] += 1
        cache_pos = rope_pos = n
        ids = [self.script[0]]
        for _ in range(max_new - 1):
            if ids[-1] in stops or cache_pos >= lay.ctx or rope_pos >= lay.ctx:
                break
            self.calls["ar1"] += len(lay.shards) * lay.loops
            self.calls["head"] += 1
            ids.append(self.script[min(len(ids), len(self.script) - 1)])
            cache_pos += 1
            rope_pos += 1
        return {"prompt_tokens": n, "gen_ids": ids, "prefill_chunks": chunks}


class Qcs6490(MockSession):
    """Mock session over a fixture layout, or over a local export's manifest and tokenizer."""

    def __init__(self, local: Path | None = None):
        super().__init__("qcs6490")
        self.local, self.text, self.runner = local, None, None
        source = (
            FIXTURE if local is None else exports.read_object(local, "manifest.json")
        )
        self.layout = QnnLayout.parse(source)

    def memory_budget(self, repo: str) -> Budget:
        if self.local is None:
            return self.layout.budget()
        table = exports.digests(self.local, repo)
        for name in self.layout.artifacts():
            if name not in table:
                raise ValueError(f"{name} is not listed in the QNN manifest")
        return self.layout.budget(table)

    def load_artifact(self, repo: str) -> None:
        if self.local is not None:
            self.text = ExportText(self.local)

    def prepare(self, messages: Messages) -> Prompt:
        if self.text is None:
            return super().prepare(messages)
        return Prompt(
            self.text.prompt(messages), list(self.layout.eos), self.layout.ctx
        )

    def prefill(self, tokens: list[int], stops: list[int], max_new: int) -> int:
        if self.text is None:
            script = [*REPLY.encode(), EOS]
        else:
            script = self.text.encode(REPLY) + [self.layout.eos[0]]
            self.text.begin()
        self.runner = MockQnnRunner(self.layout, script)
        ids = self.runner.generate(tokens, max_new, set(stops))["gen_ids"]
        if self.text is None:
            return self.begin(ids, stops, max_new)
        self.steps = iter(ids)
        return self.decode_step()

    def decode_text(self, token: int) -> str:
        return (
            super().decode_text(token) if self.text is None else self.text.step(token)
        )


@dataclass(frozen=True)
class RunnerSpec:
    model_class: str
    scripts: tuple[str, ...]
    arrays: tuple[str, ...] = ("embed_tokens.fp16.npy", "rope_tables.npz")


DEFAULT_RUNNER = RunnerSpec("QnnHtpLLM", ("run_qnn_llm.py",))
QWEN35_RUNNER = RunnerSpec(
    "QnnHtpQwen35", ("run_qwen3_5_qcs6490.py", "qwen3_5/run_qwen3_5_qcs6490.py")
)
RUNNERS = {
    "lfm2": RunnerSpec("QnnHtpLfm3", ("run_lfm25_qc.py",)),
    "lfm3": RunnerSpec(
        "QnnHtpLfm3", ("run_lfm3_qc.py", "lfm3/run_lfm3_qcs6490.py")
    ),
    "qwen3_vl": RunnerSpec(
        "QnnHtpQwen3VL",
        ("run_qwen3_vl_qc.py", "qwen3_vl/run_qwen3_vl_qcs6490.py"),
        ("embed_tokens.fp16.npy", "mrope_inv_freq.npz"),
    ),
    "qwen3_5": QWEN35_RUNNER,
    "qwen_drive": QWEN35_RUNNER,
    "gemma4": RunnerSpec(
        "QnnHtpGemma4",
        ("run_gemma4_qc.py", "run_gemma4_qcs6490.py", "gemma4/run_gemma4_qcs6490.py"),
    ),
    "nemotron_h": RunnerSpec(
        "QnnHtpNemotronH",
        ("run_nemotron_h_qcs6490.py", "nemotron_h/run_nemotron_h_qcs6490.py"),
        ("embed_tokens.fp16.npy",),
    ),
    "raon1_nano": RunnerSpec(
        "QnnHtpRaon1Nano",
        ("run_raon_qcs6490.py", "raon/run_raon_qcs6490.py"),
        ("embed_tokens.fp16.npy", "ple_table.fp16.npy", "ple_proj.npz"),
    ),
    "flung_textdit": RunnerSpec(
        "QnnHtpFlung",
        ("run_flung_qcs6490.py", "flung/run_flung_qcs6490.py"),
        ("embed_norm.fp16.npy", "rope_tables.npz", "aux_weights.npz"),
    ),
    "Molmo3Qnn": RunnerSpec(
        "Molmo3Qnn",
        ("run_molmo3_qcs6490.py", "molmo3/run_molmo3_qcs6490.py"),
        ("embed_tokens.fp16.npy", "rope_tables.npz", "rot_q.fp16.npy", "patch_pos_embs.fp16.npy"),
    ),
    "LocateAnythingQnn": RunnerSpec(
        "LocateAnythingQnn",
        ("run_locateanything_qcs6490.py", "locateanything/run_locateanything_qcs6490.py"),
        ("embed_tokens.fp16.npy", "rope_tables.npz", "rot_q.fp16.npy"),
    ),
    "lfm2_vl": RunnerSpec("QnnHtpLfm2VL", ("run_lfm2_vl_qc.py",)),
    "minicpm_v47": RunnerSpec("QnnHtpMiniCPMV47", ("run_minicpm_v47_qcs6490.py",)),
    "unlimited_ocr2_moe64": RunnerSpec(
        "QnnHtpUnlimitedOCR2",
        ("run_unlimited_ocr2_qcs6490.py",),
        ("embed_tokens.fp16.npy", "rope_tables.npz", "vision_special.npz"),
    ),
    "paddleocr_vl": RunnerSpec(
        "QnnHtpPaddleOCRVL",
        ("run_paddleocr_vl_qcs6490.py",),
        ("embed_tokens.fp16.npy", "rope_1d.npz"),
    ),
    "granite_docling": RunnerSpec(
        "QnnHtpGraniteDocling", ("run_granite_docling_qcs6490.py",)
    ),
    "qwen3_asr": RunnerSpec(
        "QnnHtpQwen3ASR",
        ("run_qwen3_asr_qc.py",),
        ("embed_tokens.fp16.npy", "rope_tables.npz", "rot_q.fp16.npy", "mel_filters.npy"),
    ),
    "whisper": RunnerSpec(
        "QnnHtpWhisper",
        ("run_whisper_qc.py",),
        ("embed_tokens.fp16.npy", "embed_positions.fp16.npy", "mel_filters.npy"),
    ),
}
# These runners use the same positional prompt-ID interface and manifest layout.
STANDARD_ARCHES = ("", "llama", "mistral", "nanbeige_loop", "qwen3", "kanana2_o_text")
HELPERS = ("qnn_llm_lib.py", "qnn_multipd.py")
WORKER_TIMEOUT = 300


@dataclass(frozen=True)
class WorkerConfig:
    python: Path
    runner_dir: Path | None = None

    def __post_init__(self):
        # Keep a virtual environment's interpreter symlink intact.
        python = self.python.expanduser().absolute()
        if not python.is_file() or not os.access(python, os.X_OK):
            raise ValueError(f"not an executable --qc-python: {python}")
        object.__setattr__(self, "python", python)
        if self.runner_dir is not None:
            directory = self.runner_dir.expanduser().resolve()
            if not directory.is_dir():
                raise ValueError(f"not a --qc-runner directory: {directory}")
            object.__setattr__(self, "runner_dir", directory)


def _hub_snapshot(repo: str, local: Path) -> bool:
    if not re.fullmatch(r"Xylolabs/[^/]+", repo) or exports._hub() is None:
        return False
    from huggingface_hub.constants import HF_HUB_CACHE

    return (
        local.parent
        == Path(HF_HUB_CACHE).resolve()
        / ("models--" + repo.replace("/", "--"))
        / "snapshots"
        and re.fullmatch(r"[0-9a-f]{40}", local.name) is not None
    )


def _verify_blob(path: Path, target: Path, source: bytes | None = None) -> None:
    """Check the blob ID used by the Hub cache for a file without a manifest digest."""
    if path == target or not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", target.name):
        raise ValueError(f"{path.name} needs a checksum or a Hub cache blob")
    size = target.stat().st_size if source is None else len(source)
    if size == 0:
        raise ValueError(f"empty artifact {path.name}")
    if len(target.name) == 40:
        digest = hashlib.sha1(f"blob {size}\0".encode(), usedforsecurity=False)
    else:
        digest = hashlib.sha256()
    if source is None:
        with target.open("rb") as stream:
            hashlib.file_digest(stream, lambda: digest)
    else:
        digest.update(source)
    if digest.hexdigest() != target.name:
        raise ValueError(f"{path.name} does not match its Hub blob ID")


def _contexts(manifest: dict) -> set[str]:
    """Collect HTP contexts and their external blobs from the runner manifest."""

    def files(node):
        if isinstance(node, dict):
            for key, value in node.items():
                if isinstance(value, (dict, list)):
                    yield from files(value)
                elif isinstance(value, str) and (
                    value.endswith(".bin") or (value.endswith(".onnx") and "ctx" in key)
                ):
                    yield exports.relative(value)
        elif isinstance(node, list):
            for item in node:
                if isinstance(item, str) and item.endswith(("_ctx.onnx", ".bin")):
                    yield exports.relative(item)
                else:
                    yield from files(item)

    return set(files(manifest))


class DeviceExport:
    def __init__(self, repo: str, local: Path, runner_dir: Path | None):
        self.root = local.resolve()
        self.cached = _hub_snapshot(repo, self.root)
        self.table = (
            exports.digests(self.root, repo)
            if any(p.name in ("MANIFEST", "MANIFEST.json") for p in self.root.iterdir())
            else {}
        )
        if (self.root / "manifest.json").is_file():
            self.prefix = ""
        elif (self.root / "text" / "manifest.json").is_file():
            self.prefix = "text/"
        else:
            raise FileNotFoundError(f"no QNN manifest in {self.root}")
        self.model = self.root / self.prefix
        name = self.prefix + "manifest.json"
        self.verify(name)
        manifest = exports.read_object(self.root, name)
        arch = manifest.get("arch", "")
        if not arch and isinstance(manifest.get("vision"), dict):
            # The original Molmo3 and LocateAnything manifests omit arch.
            for label in ("Molmo3Qnn", "LocateAnythingQnn"):
                if any((self.root / script).is_file() for script in RUNNERS[label].scripts):
                    arch = label
                    break
        if not isinstance(arch, str):
            raise TypeError("manifest.json needs a model architecture")
        self.spec = DEFAULT_RUNNER if arch in STANDARD_ARCHES else RUNNERS.get(arch)
        if self.spec is None:
            raise ValueError(f"QCS6490 has no runner for {arch!r}")
        self.scripts = self.find_scripts(runner_dir)
        arch_version = manifest.get("htp_arch", manifest.get("qnn_htp_arch"))
        # LFM2.5-VL manifests identify the HTP target in their context names.
        if (
            arch_version is None
            and arch == "lfm2_vl"
            and str(manifest.get("lm_head_ctx", "")).endswith("_htpv68_ctx.onnx")
        ):
            arch_version = HTP_ARCH
        context_key = "max_target_positions" if arch == "whisper" else "ctx_len"
        ctx = manifest.get(context_key)
        if arch_version != HTP_ARCH or type(ctx) is not int or ctx < 1:
            raise ValueError(f"the QNN manifest needs HTP v68 and a positive {context_key}")
        self.ctx = min(ctx, self._prompt_limit(manifest, ctx))
        # Qwen-Drive's text CLI loads only the VLM backbone and its output head.
        graphs = (
            {key: manifest[key] for key in ("shards", "lm_head_splits")}
            if arch == "qwen_drive"
            else manifest
        )
        names = _contexts(graphs)
        layout = None
        if self.spec.model_class in ("QnnHtpLLM", "QnnHtpLfm3", "QnnHtpQwen3VL"):
            layout = QnnLayout.parse(manifest)
            names.update(layout.artifacts())
        if not names:
            raise ValueError("the QNN manifest names no HTP contexts")
        # Some packs omit the binary filename for a standalone graph.
        for context in tuple(p for p in names if p.endswith(".onnx")):
            candidate = context.removesuffix(".onnx") + "_qnn.bin"
            if candidate in self.table or (self.model / candidate).is_file():
                names.add(candidate)
        arrays = set(self.spec.arrays)
        if manifest.get("quarot") and self.spec.model_class in IMAGE_REQUIRED:
            arrays.add("rot_q.fp16.npy")
        if manifest.get("ple_dim", 0) and self.spec.model_class == "QnnHtpGemma4":
            arrays.update(("ple_embed.int8.npy", "ple_embed_scale.fp16.npy", "ple_proj.npz"))
        if arch != "qwen_drive":
            arrays.update(
                p.name for p in self.model.iterdir() if p.suffix in (".npy", ".npz")
            )
        self.tokenizer = (
            self.prefix + "tokenizer.json"
            if (self.model / "tokenizer.json").is_file()
            else "tokenizer.json"
        )
        self.required = {self.tokenizer, *(self.prefix + p for p in names | arrays)}
        paths = {p: exports.artifact(self.root, p) for p in sorted(self.required)}
        ram = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
        if layout is not None:
            table = {p: self.table.get(self.prefix + p, ("", None)) for p in layout.artifacts()}
            self.budget = layout.budget(table)._replace(available=ram)
        else:
            declared_mb = manifest.get("total_ar1_bin_mb", manifest.get("total_bin_mb"))
            binaries = {paths[self.prefix + n] for n in names if n.endswith(".bin")}
            weights = (
                round(declared_mb * 1_000_000)
                if type(declared_mb) in (int, float) and 0 < declared_mb < 2**64 / 1_000_000
                else sum(p.stat().st_size for p in binaries)
            )
            self.budget = Budget(ram, weights, 0, 0)

    def _prompt_limit(self, manifest, ctx):
        model = self.spec.model_class
        if model == "QnnHtpFlung" or (model in IMAGE_LIMITS and model != "QnnHtpQwen3VL"):
            past = manifest.get("past_len", ctx)
            if type(past) is not int or past < 1:
                raise ValueError("the QNN manifest needs a positive past_len")
            return past
        return ctx

    def verify(self, name: str) -> None:
        if name in self.table:
            exports.verify(self.root, [name], self.table)
        elif self.cached:
            _verify_blob(self.root / name, exports.artifact(self.root, name))
        else:
            raise ValueError(f"{name} is not listed in the export's manifest")

    def find_scripts(self, runner_dir: Path | None) -> list[Path]:
        if runner_dir is None:
            if not self.cached:
                raise ValueError(
                    "QCS6490 needs a Xylolabs Hub cache snapshot or a separate --qc-runner directory"
                )
            name = next(
                (p for p in self.spec.scripts if (self.root / p).is_file()),
                self.spec.scripts[0],
            )
            files = [self.root / name]
            files.extend(self.root / p for p in HELPERS if p in self.table or (self.root / p).is_file())
            for file in files:
                exports.artifact(self.root, file.relative_to(self.root).as_posix())
            return files

        if (
            runner_dir.is_relative_to(self.root)
            or any(p.parent.name == "snapshots" for p in (runner_dir, *runner_dir.parents))
            or (runner_dir / ".cache" / "huggingface" / "download").is_dir()
        ):
            raise ValueError("--qc-runner needs a separate local source directory")
        candidates = (*self.spec.scripts, *(Path(p).name for p in self.spec.scripts))
        name = next((p for p in candidates if (runner_dir / p).is_file()), None)
        if name is None:
            raise FileNotFoundError(f"missing {self.spec.scripts[0]} in {runner_dir}")
        names = [name]
        for helper in HELPERS:
            for p in dict.fromkeys(((Path(name).parent / helper).as_posix(), helper)):
                if (runner_dir / p).is_file():
                    names.append(p)
                    break
        for name in names:
            exports.artifact(runner_dir, name)
        return [runner_dir / p for p in names]

    def stage_scripts(self, destination: Path, *, local: bool) -> None:
        for script in self.scripts:
            if local:
                shutil.copyfile(script, destination / script.name)
                continue
            name = script.relative_to(self.root).as_posix()
            target = exports.artifact(self.root, name)
            data = target.read_bytes()
            if name in self.table:
                digest, size = self.table[name]
                if not data or (size is not None and size != len(data)):
                    raise ValueError(f"{name} has the wrong size")
                if hashlib.sha256(data).hexdigest() != digest:
                    raise ValueError(f"{name} does not match its SHA-256")
            _verify_blob(script, target, data)
            (destination / script.name).write_bytes(data)


class QnnSession:
    reusable = True
    allow_short_generation = True

    def __init__(self, repo: str, local: Path, config: WorkerConfig):
        self.export = DeviceExport(repo, local, config.runner_dir)
        self.config = config
        self.child = None
        self.connection = None
        self.reply_pipe = None
        self.temp = None
        self.media = None
        self.media_pending = False
        self.finished_without_stop_id = False

    def device(self) -> tuple[str, str]:
        return "qcs6490", "0"

    def placement(self) -> Literal["on_device"]:
        return "on_device"

    def health(self) -> bool:
        return self.child is None or self.child.poll() is None

    def memory_budget(self, repo: str) -> Budget:
        return self.export.budget

    def load_artifact(self, repo: str) -> None:
        if self.child is not None:
            return
        try:
            from tokenizers import Tokenizer
        except ImportError as error:
            raise RuntimeError("QCS6490 requires the exports extra") from error
        for path in sorted(self.export.required):
            self.export.verify(path)
        self.tokenizer = Tokenizer.from_file(
            str(self.export.root / self.export.tokenizer)
        ).compile()
        self.temp = TemporaryDirectory(prefix="xylo-qc-")
        directory = Path(self.temp.name)
        self.export.stage_scripts(directory, local=self.config.runner_dir is not None)
        self.connection, endpoint = socket.socketpair()
        with endpoint:
            self.child = Popen(
                [
                    str(self.config.python),
                    "-IBu",
                    str(Path(__file__).with_name("qcs6490_worker.py")),
                    str(directory / self.export.scripts[0].name),
                    self.export.spec.model_class,
                    str(self.export.model),
                ],
                stdin=endpoint,
                stdout=endpoint,
                start_new_session=True,
            )
        self.connection.settimeout(WORKER_TIMEOUT)
        self.reply_pipe = self.connection.makefile("rb")
        self._exchange("load", "loaded")

    def _exchange(self, command: str, expected: str, **fields) -> dict:
        try:
            self.connection.sendall(encode_line({"type": command, **fields}))
            reply = read_line(self.reply_pipe)
            if reply is None:
                raise RuntimeError("worker closed its output")
            if reply.get("type") == "error":
                raise RuntimeError(reply.get("message") or "worker reported an error")
            if reply.get("type") != expected:
                raise RuntimeError(f"expected {expected!r} reply")
            return reply
        except (OSError, ValueError, TypeError, RuntimeError, RecursionError) as error:
            self.reusable = False
            raise RuntimeError(f"QCS6490 {command}: {error}") from error

    @contextmanager
    def media_input(self, kind: str, source: str | Path | bytes, max_new: int | None):
        limits = IMAGE_LIMITS if kind == "image" else AUDIO_LIMITS
        if (default := limits.get(self.export.spec.model_class)) is None:
            raise ValueError(f"this QCS6490 export does not accept {kind} input")
        staging = (
            TemporaryDirectory(prefix=f"xylo-{kind}-")
            if isinstance(source, bytes)
            else nullcontext()
        )
        with staging as directory:
            if isinstance(source, bytes):
                if not source:
                    raise ValueError(f"empty {kind} data")
                path = Path(directory) / ("audio.wav" if kind == "audio" else "image")
                path.write_bytes(source)
            elif isinstance(source, (str, Path)):
                path = Path(source).expanduser().resolve(strict=True)
                if not path.is_file():
                    raise ValueError(f"{kind} input must be a file")
            else:
                raise TypeError(f"{kind} input must be a file path or bytes")
            limit = max_new or default
            self.media = kind, str(path), limit
            try:
                yield limit
            finally:
                self.media = None
                if self.media_pending:
                    self.media_pending = False
                    self._exchange("discard", "discarded")

    def prepare(self, messages: Messages) -> Prompt:
        system = None
        if (
            self.export.spec == DEFAULT_RUNNER
            and len(messages) == 2
            and messages[0]["role"] == "system"
        ):
            system = messages[0]["content"]
            messages = messages[1:]
        prompt = single_user(messages, "QCS6490")
        model = self.export.spec.model_class
        kind, path, limit = self.media or (None, None, None)
        if kind is None:
            if model in IMAGE_REQUIRED:
                raise ValueError("this QCS6490 export needs an image")
            if model in AUDIO_LIMITS:
                raise ValueError("this QCS6490 export needs audio")
            if not prompt:
                raise ValueError("QCS6490 needs a nonempty user prompt")
        if kind == "audio" and prompt:
            raise ValueError("QCS6490 speech input takes an audio-only user message")
        skip_special = model != "QnnHtpUnlimitedOCR2"
        self.text = TextStream(lambda ids: self.tokenizer.decode(ids, skip_special_tokens=skip_special))
        self.media_text = None
        if kind == "audio":
            reply = self._exchange("prepare_audio", "prepared", path=path, max_new=limit)
            if reply.get("reusable") is False:
                self.reusable = False
        else:
            reply = self._exchange("prepare", "prepared", prompt=prompt, system=system, image=path)
        ids, stops = reply.get("ids"), reply.get("stops")
        if not token_ids(ids) or not token_ids(stops) or not stops:
            self.reusable = False
            raise RuntimeError("invalid QCS6490 prompt or stop IDs")
        self.media_pending = kind is not None
        return Prompt(ids, stops, self.export.ctx)

    def generate(
        self,
        tokens: list[int],
        stops: list[int],
        max_new: int,
        emit: Callable[[int], None],
    ) -> list[int]:
        self.media_pending = False
        reply = self._exchange("generate", "generated", max_new=max_new)
        ids, stopped = reply.get("ids"), reply.get("stopped")
        if (
            type(stopped) is not bool
            or not token_ids(ids)
            or len(ids) > max_new
            or (not ids and not stopped)
            or any(token in stops for token in ids[:-1])
        ):
            self.reusable = False
            raise RuntimeError("invalid QCS6490 generated IDs")
        self.finished_without_stop_id = stopped
        if self.media is not None:
            text = reply.get("text")
            if text is not None and not isinstance(text, str):
                self.reusable = False
                raise RuntimeError("invalid QCS6490 reply text")
            self.media_text = self.text.decode(ids) if text is None else text
            return ids
        for token in ids:
            if token not in stops:
                emit(token)
        return ids

    def decode_text(self, token: int) -> str:
        return self.text.step(token)

    def flush_text(self) -> str:
        return self.text.flush() if self.media_text is None else self.media_text

    def close(self) -> None:
        try:
            if self.reply_pipe is not None:
                self.reply_pipe.close()
            if self.connection is not None:
                self.connection.close()
            if self.child is not None:
                child, self.child = self.child, None
                try:
                    timeout = (
                        WORKER_TIMEOUT
                        if self.export.spec.model_class == "QnnHtpWhisper"
                        else 5
                    )
                    child.wait(timeout=timeout)
                except TimeoutExpired:
                    try:
                        os.killpg(child.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    child.wait()
        finally:
            if self.temp is not None:
                self.temp.cleanup()
                self.temp = None


def plugin(config: WorkerConfig | None = None) -> Plugin:
    def inventory(repo: str, mode: str, local: Path | None):
        if mode == "mock":
            return ("mock:0",)
        return ("0",) if mode == "device" and config and local is not None else ()

    def session(repo: str, device: str, local: Path | None):
        if device == "mock:0":
            return Qcs6490(local)
        if device == "0" and config is not None and local is not None:
            return QnnSession(repo, local, config)
        raise RuntimeError(f"unavailable QCS6490 device {device}")

    def unavailable_reason(mode: str) -> str | None:
        if mode == "device":
            return "Provide an export and --qc-python with onnxruntime-qnn."
        return None

    return Plugin(
        "qcs6490",
        inventory,
        session,
        files=FILES,
        inspect_export=inspect_export if config is None else None,
        unavailable_reason=unavailable_reason,
    )
