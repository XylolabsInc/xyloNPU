# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

"""Single-request client of tensix_runner.serve_worker protocol 1.

`export_from_args` takes the arguments of `tensix-runner run` after the prompt and maps
them onto the worker's `load`, `render` and `generate` fields."""

import argparse
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from subprocess import PIPE, Popen
from typing import Literal

from .. import exports
from ..api import Budget, Messages, Plugin, Prompt

LIMIT = 16 * 1024 * 1024


def inspect_export(repo: str, local: Path, full: bool) -> dict:
    """Check a manager bundle or a selected runner variant. Never run bundle scripts."""
    if not local.is_dir():
        raise ValueError("select a Tensix export directory")
    if (local / "bundle_config.json").is_file() or (
        local / "tt_kernel_manifest.json"
    ).is_file():
        exports.verify(
            local,
            ["bundle_config.json", "tt_kernel_manifest.json"],
            exports.digests(local, repo),
        )
        bundle = exports.read_object(local, "bundle_config.json")
        kernel = exports.read_object(local, "tt_kernel_manifest.json")
        weights = kernel.get("weights")
        engine = "tt-strata" if repo.endswith("-Strata-tt-model") else "tensix-runner"
        if (
            bundle.get("bundle_repo") != repo
            or bundle.get("engine") != engine
            or not isinstance(weights, dict)
            or not isinstance(weights.get("repo_id"), str)
            or not weights["repo_id"]
            or not isinstance(weights.get("revision"), str)
            or not weights["revision"]
            or weights["repo_id"] != bundle.get("weights_repo")
            or weights["revision"] != bundle.get("weights_revision")
            or type(bundle.get("chips")) is not int
            or bundle["chips"] <= 0
            or kernel.get("device_count") != bundle["chips"]
        ):
            raise ValueError(f"inconsistent Tensix bundle metadata for {repo}")
        return {
            "format": "tt-model",
            "engine": engine,
            "weights_repo": weights["repo_id"],
            "revision": weights["revision"],
            "chips": bundle["chips"],
        }

    if any(p.name == "manifest.json" for p in local.iterdir()):
        table = exports.digests(local, repo, json_name="manifest.json")
        exports.verify(local, table, table)
        return {"format": "manifest.json", "files": len(table)}

    if not (local / "tensix_pack.json").is_file():
        variants = sorted(p.parent.name for p in local.glob("*/tensix_pack.json"))
        if variants:
            raise ValueError(
                f"select a packed variant with --path: {', '.join(variants)}"
            )
        raise FileNotFoundError(
            f"{local} needs tensix_pack.json, manifest.json or a tt-model bundle"
        )

    root = (
        local
        if any((local / f).is_file() for f in ("MANIFEST", "MANIFEST.json"))
        else local.parent
    )
    table = exports.digests(root, repo)
    prefix = "" if root == local else local.name + "/"
    files = ["tensix_pack.json", "tokenizer.json", "config.json"]
    pack = exports.read_object(local, "tensix_pack.json")
    if (
        pack.get("format") != "tensix-bfp-tiles"
        or not isinstance(pack.get("tensors"), dict)
        or not pack["tensors"]
    ):
        raise ValueError("invalid tensix_pack.json tensor map")
    index = "model.safetensors.index.json"
    if (local / index).exists() or prefix + index in table:
        files.append(index)
        mapping = exports.read_object(local, index).get("weight_map")
        if not isinstance(mapping, dict) or not mapping:
            raise ValueError(f"{index} needs a weight_map")
        shards = {exports.relative(name) for name in mapping.values()}
        if any(not name.endswith(".safetensors") for name in shards):
            raise ValueError(f"invalid shard in {index}")
    else:
        shards = {"model.safetensors"}
    files.extend(sorted(shards))
    files.extend(
        p.name
        for p in local.iterdir()
        if p.suffix in (".json", ".jinja", ".safetensors")
    )
    exports.verify(root, (prefix + name for name in files), table)
    return {"format": "tensix-bfp-tiles", "shards": len(shards)}


@dataclass(frozen=True)
class Export:
    """An operator-supplied, preflighted text export for an already reserved chip.

    Option defaults follow `tensix-runner run`. `kernels` names a tensix-kernels checkout and
    is passed to the worker as `TENSIX_KERNELS`. `simulator` expects a worker on ttsim."""

    repo: str
    directory: Path
    worker_python: Path
    device_id: int
    context: int
    stops: tuple[int, ...]
    budget: Budget
    trace: bool = False
    trace_mb: int = 64
    kernels: Path | None = None
    think: bool = False
    passes: int | None = None
    simulator: bool = False
    env: dict[str, str] = field(default_factory=dict)


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError(message)


def _parser() -> argparse.ArgumentParser:
    # Names and defaults match `tensix-runner run`; options the worker protocol cannot
    # carry are refused rather than ignored.
    p = _Parser(
        prog="tensix-runner run",
        add_help=False,
        exit_on_error=False,
        allow_abbrev=False,
    )
    p.add_argument("export")
    p.add_argument(
        "--python", required=True, help="the runner environment's interpreter"
    )
    p.add_argument("--max-seq", type=int, default=2048)
    p.add_argument("--device-id", type=int, default=0)
    p.add_argument("--trace", action="store_true")
    p.add_argument("--trace-mb", type=int, default=64)
    p.add_argument("--kernels", default=os.environ.get("TENSIX_KERNELS"))
    p.add_argument("--think", action="store_true")
    p.add_argument("--passes", type=int)
    p.add_argument("--max-new", type=int)
    p.add_argument("--stop", type=int, action="append", required=True)
    p.add_argument("--budget", type=int, nargs=4, metavar="BYTES", required=True)
    p.add_argument("--simulator", action="store_true")
    for name in ("--temperature", "--top-k", "--top-p", "--seed", "--chips"):
        p.add_argument(name)
    for name in ("--do-sample", "--raw", "--bfp4-lofi", "--head-lofi", "--topk-swar"):
        p.add_argument(name, action="store_true")
    p.add_argument("--image", action="append")
    p.add_argument("--audio", action="append")
    return p


def export_from_args(repo: str, argv: list[str]) -> tuple[Export, int | None]:
    """Build an Export from `EXPORT_DIR --python PY --stop ID --budget A W K S [options]`,
    returning it with any `--max-new`."""
    try:
        a = _parser().parse_args(argv)
    except argparse.ArgumentError as error:
        raise ValueError(str(error)) from error
    if any(not 0 <= value < 2**64 for value in a.budget):
        from .._core import BudgetError

        raise BudgetError("memory budget entries must be unsigned 64-bit byte counts")
    if a.max_new is not None and a.max_new < 1:
        raise ValueError("--max-new must be positive")
    if a.temperature not in (None, "0") or a.top_k or a.top_p or a.seed or a.do_sample:
        raise ValueError("the adapter decodes greedily; drop the sampling options")
    if a.chips not in (None, "1"):
        raise ValueError("worker protocol 1 drives one chip")
    unsupported = [
        n
        for n in ("raw", "bfp4_lofi", "head_lofi", "topk_swar", "image", "audio")
        if getattr(a, n)
    ]
    if unsupported:
        raise ValueError(
            f"worker protocol 1 has no field for --{unsupported[0].replace('_', '-')}"
        )
    if a.trace and a.kernels:
        raise ValueError("--trace and --kernels cannot be used together")
    export = Export(
        repo,
        Path(a.export),
        Path(a.python),
        a.device_id,
        a.max_seq,
        tuple(a.stop),
        Budget(*a.budget),
        trace=a.trace,
        trace_mb=a.trace_mb,
        kernels=Path(a.kernels) if a.kernels else None,
        think=a.think,
        passes=a.passes,
        simulator=a.simulator,
    )
    return export, a.max_new


class Tensix:
    def __init__(self, export: Export):
        self.export = export
        self.child = None
        self.pending = False

    def device(self) -> tuple[str, str]:
        return "tensix", str(self.export.device_id)

    def placement(self) -> Literal["on_device", "sim"]:
        return "sim" if self.export.simulator else "on_device"

    def health(self) -> bool:
        e = self.export
        return (
            e.worker_python.is_absolute()
            and e.worker_python.is_file()
            and os.access(e.worker_python, os.X_OK)
            and e.directory.is_absolute()
            and (e.directory / "tokenizer.json").is_file()
            and e.device_id >= 0
            and e.context > 0
            and e.context % 32 == 0
            and e.trace_mb >= 0
            and not (e.trace and e.kernels)
            and (e.kernels is None or e.kernels.is_dir())
            and (e.passes is None or e.passes > 0)
            and bool(e.stops)
            and all(type(t) is int and 0 <= t < 2**32 for t in e.stops)
        )

    def memory_budget(self, repo: str) -> Budget:
        if repo != self.export.repo:
            raise ValueError("export ID mismatch")
        return self.export.budget

    def _send(self, kind: str, **fields) -> None:
        data = json.dumps({"type": kind, **fields}).encode()
        if len(data) > LIMIT:
            raise ValueError("request exceeds worker frame limit")
        self.child.stdin.write(len(data).to_bytes(4, "little") + data)
        self.child.stdin.flush()

    def _read(self, size: int) -> bytes:
        data = self.child.stdout.read(size)
        if len(data) != size:
            raise RuntimeError("truncated Tensix frame")
        return data

    def _expect(self, kind: str) -> dict:
        size = int.from_bytes(self._read(4), "little")
        if not 0 < size <= LIMIT:
            raise RuntimeError("invalid Tensix frame size")
        reply = json.loads(self._read(size))
        got = reply.get("type") if isinstance(reply, dict) else None
        if got == "error":
            raise RuntimeError(
                f"Tensix worker {reply.get('kind')} error: {reply.get('msg')}"
            )
        if got != kind:
            raise RuntimeError(f"expected Tensix {kind} reply, see worker stderr")
        if kind in ("token", "done") and reply.get("id") != "1":
            raise RuntimeError("wrong Tensix generation ID")
        return reply

    def load_artifact(self, repo: str) -> None:
        try:
            from tokenizers import Tokenizer
        except ImportError as error:
            raise RuntimeError("Tensix requires the tensix extra") from error

        e = self.export
        tokenizer = Tokenizer.from_file(str(e.directory / "tokenizer.json")).compile()
        self.decoder = tokenizer.decode_stream(skip_special_tokens=True)
        env = {**os.environ, **e.env}
        if e.kernels is not None:
            env["TENSIX_KERNELS"] = str(e.kernels)
        self.child = Popen(
            [str(e.worker_python), "-m", "tensix_runner.serve_worker"],
            stdin=PIPE,
            stdout=PIPE,
            env=env,
        )
        self._send("hello", proto=1)
        if self._expect("hello").get("proto") != 1:
            raise RuntimeError("unsupported Tensix protocol")
        load = {
            "dir": str(e.directory),
            "max_seq": e.context,
            "trace_mb": e.trace_mb if e.trace else 0,
            "trace": e.trace,
            "kernels": e.kernels is not None,
            "device_id": e.device_id,
        }
        if e.passes is not None:
            load["passes"] = e.passes
        self._send("load", **load)
        loaded = self._expect("loaded")
        if loaded.get("max_seq") != e.context or loaded.get("embedding") is not None:
            raise RuntimeError("expected a matching text export")
        device = loaded.get("device")
        if not isinstance(device, dict) or device.get("simulator") is not e.simulator:
            raise RuntimeError("worker device does not match the requested placement")

    def prepare(self, messages: Messages) -> Prompt:
        self._send("render", messages=messages, think=self.export.think)
        text = self._expect("rendered").get("text")
        if not isinstance(text, str) or not text:
            raise RuntimeError("missing Tensix rendered text")
        self._send("encode", text=text)
        ids = self._expect("encoded").get("ids")
        if not isinstance(ids, list) or any(
            type(i) is not int or not 0 <= i < 2**32 for i in ids
        ):
            raise RuntimeError("invalid Tensix prompt IDs")
        return Prompt(ids, list(self.export.stops), self.export.context)

    def prefill(self, tokens: list[int], stops: list[int], max_new: int) -> int:
        self._send("generate", id="1", tokens=tokens, stop_ids=stops, max_new=max_new)
        self.pending = True
        self.count = 0
        self.prompt_tokens = len(tokens)
        return self.decode_step()

    def decode_step(self) -> int:
        token = self._expect("token").get("t")
        if type(token) is not int or not 0 <= token < 2**32:
            raise RuntimeError("invalid Tensix token")
        self.count += 1
        self.reason = "stop" if token in self.export.stops else "length"
        return token

    def decode_text(self, token: int) -> str:
        return self.decoder.step(token) or ""

    def finish(self) -> None:
        done = self._expect("done")
        self.pending = False
        if (
            done.get("reason") != self.reason
            or done.get("n_new") != self.count
            or done.get("n_prompt", self.prompt_tokens) != self.prompt_tokens
        ):
            raise RuntimeError("inconsistent Tensix completion")

    def close(self) -> None:
        if self.child is None:
            return
        # Let the worker release its handle, including on a broken streaming sink.
        try:
            if self.pending:
                self._send("cancel", id="1")
            self._send("exit")
        except BrokenPipeError:
            pass
        finally:
            self.child.communicate()
        if self.child.returncode:
            raise RuntimeError(
                f"Tensix worker exited with code {self.child.returncode}"
            )


def plugin(export: Export | None = None) -> Plugin:
    def inventory(repo: str, mode: str, local: Path | None):
        if export is None or repo != export.repo:
            return ()
        if mode != ("sim" if export.simulator else "device"):
            return ()
        if local is None:
            inspect_export(repo, export.directory, False)
        elif local != export.directory:
            raise ValueError("worker and selected Tensix export paths differ")
        return (str(export.device_id),)

    def session(repo: str, device: str, local: Path | None) -> Tensix:
        if export is None or repo != export.repo or device != str(export.device_id):
            raise RuntimeError("no reserved export")
        return Tensix(export)

    return Plugin("tensix", inventory, session, inspect_export=inspect_export)
