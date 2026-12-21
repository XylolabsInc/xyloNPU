# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

"""DX-M1 adapter. A local export runs through dx-open-runtime's planner and prompt driver
with scripted IDs; without one, `--mock` uses a fixture of `dx_open.Llm`. The runtime has
no host simulator, and no device path is offered."""

import struct
import zlib
from pathlib import Path

from .. import _core, exports
from ..api import Budget, Files, Messages, Plugin, Prompt
from .mock import EOS, ExportText, MockSession

FILES = Files(
    (
        "MANIFEST.json",
        "MANIFEST",
        "pack/*.json",
        "pack/*.txt",
        "pack/chat_template.jinja",
        "graphs/*.dxnn",
        "pack/graphs/*.dxnn",
        "*.dxnn",
    ),
    ("audio/*", "vision/*", "prefill*/*"),
)
CONTEXT = 4096
REPLY = "mock dx-m1"


def _check_graph(path: Path) -> None:
    # Match dxnn::Container's v9 preamble and bounded header read, also in
    # builds without the optional dense decoder.
    with path.open("rb") as graph:
        prefix = graph.read(32)
        if len(prefix) != 32:
            raise ValueError(f"truncated DXNN header in {path.name}")
        magic, version, size, checksum = struct.unpack_from("<4sIQI", prefix)
        if magic != b"DXNN" or version != 9 or not 0 < size <= 4 << 20:
            raise ValueError(f"{path.name} needs a DXNN v9 header")
        raw = graph.read(size)
        if len(raw) != size or zlib.crc32(raw) != checksum:
            raise ValueError(f"DXNN header checksum mismatch in {path.name}")


def inspect_export(repo: str, local: Path, full: bool) -> dict:
    """Check one selected graph or the decode set, excluding separate prefill sets."""
    root = local
    if local.is_file():
        if local.suffix != ".dxnn":
            raise ValueError("select a .dxnn graph or the export directory")
        root = next(
            (
                p
                for p in local.parents
                if (p / "MANIFEST.json").is_file() or (p / "MANIFEST").is_file()
            ),
            local.parent,
        )
    table = exports.digests(root, repo)
    llm = local.is_dir() and ("pack/dims.txt" in table or "pack/layout.txt" in table)
    if local.is_file():
        paths = [local.relative_to(root).as_posix()]
    elif llm:
        paths = [p for p in table if p.startswith("graphs/") and p.endswith(".dxnn")]
    else:
        paths = [p for p in table if p.endswith(".dxnn")]
    if not paths:
        raise FileNotFoundError(
            "expected a .dxnn graph or a populated graphs/ directory"
        )
    metadata = []
    if llm:
        metadata = [
            p
            for p in table
            if p.startswith("pack/") and p.endswith((".txt", ".json", ".jinja"))
        ]
        # Include local overrides, so the native driver cannot select an unlisted file.
        metadata.extend(
            p.relative_to(root).as_posix()
            for p in (root / "pack").glob("*")
            if p.suffix in (".txt", ".json", ".jinja")
        )
        if any(
            p.relative_to(root).as_posix() not in table
            for p in root.glob("graphs/*.dxnn")
        ):
            raise ValueError("unlisted DXNN graph in graphs/")
    exports.verify(root, [*metadata, *paths], table)
    for name in paths:
        _check_graph(root / name)
    return {"format": "dx_open_llm" if llm else "dxnn", "graphs": len(paths)}


class MockLlm:
    def __init__(self, pack: str, graphs: str, *, ctx: int):
        if (
            not pack.endswith("-DEEPX/pack")
            or graphs != pack.removesuffix("pack") + "graphs"
        ):
            raise ValueError("expected matching pack/ and graphs/ directories")
        self.context = ctx

    def generate(
        self, prompt: list[int], *, max_new: int, temperature: float, stop_at_eos: bool
    ):
        if (
            not prompt
            or len(prompt) > self.context
            or temperature != 0
            or not stop_at_eos
        ):
            raise ValueError("invalid mock dx_open.Llm call")
        return [*REPLY.encode(), EOS][:max_new]


class DxM1(MockSession):
    def __init__(self):
        super().__init__("dx-m1")
        self.model = None

    def load_artifact(self, repo: str) -> None:
        self.model = MockLlm(f"{repo}/pack", f"{repo}/graphs", ctx=CONTEXT)

    def prefill(self, tokens: list[int], stops: list[int], max_new: int) -> int:
        if self.model is None:
            raise RuntimeError("load the DX-M1 artifact first")
        ids = self.model.generate(
            tokens, max_new=max_new, temperature=0.0, stop_at_eos=True
        )
        return self.begin(ids, stops, max_new)

    def close(self) -> None:
        self.model = None
        super().close()


class DxM1Export:
    """A published export's dims, graph list and dx-rt memory plan, driven by dx-llm."""

    def __init__(self, root: Path, context: int = CONTEXT):
        native = getattr(_core, "DxM1Export", None)
        if native is None:
            raise RuntimeError("this build has no dx-m1 backend")
        self.root = root
        self.native = native(str(root), context)
        self.text = None

    def info(self) -> dict:
        return self.native.info()

    def device(self) -> tuple[str, str]:
        return self.native.device()

    def health(self) -> bool:
        return self.native.health()

    def placement(self) -> str:
        return self.native.placement()

    def memory_budget(self, repo: str) -> Budget:
        return Budget(*self.native.memory_budget(repo))

    def load_artifact(self, repo: str) -> None:
        self.text = ExportText(self.root / "pack")
        self.native.load_artifact(repo)

    def prepare(self, messages: Messages) -> Prompt:
        return Prompt(
            self.text.prompt(messages), self.native.eos(), self.native.context()
        )

    def prefill(self, tokens: list[int], stops: list[int], max_new: int) -> int:
        self.native.set_script(self.text.encode(REPLY) + self.native.eos()[:1])
        self.text.begin()
        return self.native.prefill(tokens, stops, max_new)

    def decode_step(self) -> int:
        return self.native.decode_step()

    def decode_text(self, token: int) -> str:
        return self.text.step(token)

    def finish(self) -> None:
        self.native.finish()

    def close(self) -> None:
        self.native.close()


def plugin() -> Plugin:
    def inventory(repo: str, mode: str, local: Path | None):
        if mode != "mock":
            return ()
        if local is not None:
            dims = local / "pack/dims.txt"
            if not hasattr(_core, "DxM1Export") or not dims.is_file():
                return ()
            # The linked dense driver only reads numeric dims, not keyed model layouts.
            with exports.artifact(local, "pack/dims.txt").open("rb") as f:
                if not f.read(1).isdigit():
                    return ()
        return ("mock:0",)

    def session(repo: str, device: str, local: Path | None):
        return DxM1() if local is None else DxM1Export(local)

    return Plugin(
        "dx-m1", inventory, session, files=FILES, inspect_export=inspect_export
    )
