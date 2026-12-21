# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

"""QCS6490 DragonWing adapter, mock only. It reads an export's `manifest.json` the way the
QNN HTP v68 runner does and follows its generation loop: chunked prefill through the AR-P
shard contexts, then single-step AR1 decode with KV in a ring of `past_len` slots. It never
imports QNN or ONNX Runtime or runs a script from the export."""

import math
from dataclasses import dataclass
from pathlib import Path

from .. import exports
from ..api import Budget, Files, Messages, Plugin, Prompt
from .mock import EOS, ExportText, MockSession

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


def plugin() -> Plugin:
    def inventory(repo: str, mode: str, local: Path | None):
        return ("mock:0",) if mode == "mock" else ()

    def session(repo: str, device: str, local: Path | None):
        return Qcs6490(local)

    return Plugin(
        "qcs6490", inventory, session, files=FILES, inspect_export=inspect_export
    )
