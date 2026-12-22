# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

"""ARIES adapter. A local `.mxqpack` runs on an MLA100 card, on aries-open-runtime's CpuSim
(`--sim`) or on its mock device (`--mock`); without one, `--mock` uses a fixture of
`PackLlmRunner`."""

import zlib
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

from .. import _core, exports
from ..api import Budget, Files, Messages, Plugin, Prompt, TextStream, single_user
from .mock import EOS, MockSession

# Top-level packs only. Name another variant's file with an explicit export path.
FILES = Files(("MANIFEST", "MANIFEST.json", "*.mxqpack"), ("*/*",))
CONTEXT = 2048
DEVICES = Path("/dev")


class Report(NamedTuple):
    generated_ids: list[int]


class MockPackLlmRunner:
    def __init__(self, bundle: str):
        if not bundle.endswith("-Mobilint-ARIES/fixture.mxqpack"):
            raise ValueError("expected an ARIES .mxqpack fixture")

    def generate_ids(
        self, ids: list[int], max_tokens: int, stop_at_eos: bool
    ) -> Report:
        if not ids or not stop_at_eos:
            raise ValueError("invalid mock pack generation")
        return Report([*b"mock aries", EOS][:max_tokens])


class Aries(MockSession):
    def __init__(self):
        super().__init__("aries")
        self.runner = None

    def load_artifact(self, repo: str) -> None:
        self.runner = MockPackLlmRunner(f"{repo}/fixture.mxqpack")

    def prefill(self, tokens: list[int], stops: list[int], max_new: int) -> int:
        if self.runner is None:
            raise RuntimeError("load the ARIES bundle first")
        report = self.runner.generate_ids(tokens, max_new, True)
        return self.begin(report.generated_ids, stops, max_new)

    def close(self) -> None:
        self.runner = None
        super().close()


def listed(root: Path) -> list[str]:
    """Top-level packs in the order of the export's manifest. The first is the default."""
    if not any((root / f).is_file() for f in ("MANIFEST", "MANIFEST.json")):
        return []
    try:
        names = exports.digests(root)
    except ValueError:  # an empty or damaged manifest names no default
        return []
    return [n for n in names if "/" not in n and n.endswith(".mxqpack")]


def default_files(root: Path) -> tuple[str, ...]:
    names = listed(root)
    if not names:
        raise ValueError("the export's manifest lists no top-level .mxqpack")
    return (names[0],)


def pack_file(local: Path) -> tuple[Path, Path]:
    """The `.mxqpack` to load and the export root that holds its MANIFEST. A directory gives
    the manifest's first pack, or the only one if that was not downloaded."""
    if local.is_dir():
        packs = sorted(local.glob("*.mxqpack"))
        first = [local / name for name in listed(local)[:1]]
        if first and first[0] in packs:
            return first[0], local
        if len(packs) != 1:
            raise ValueError(f"{local} holds {len(packs)} top-level packs; name one")
        return packs[0], local
    if local.suffix != ".mxqpack" or not local.is_file():
        raise ValueError(f"{local} is not an .mxqpack file")
    for root in (local.parent, local.parent.parent):
        if any((root / f).is_file() for f in ("MANIFEST", "MANIFEST.json")):
            return local, root
    raise FileNotFoundError(f"no MANIFEST beside {local}")


def inspect_export(repo: str, local: Path, full: bool) -> dict:
    pack, root = pack_file(local)
    name = pack.relative_to(root).as_posix()
    exports.verify(root, [name], exports.digests(root, repo))
    with pack.open("rb") as f:
        header = f.read(64)
    version = int.from_bytes(header[4:6], "little")
    if len(header) != 64 or header[:4] != b"MXQP" or version not in (1, 2):
        raise ValueError(f"{name} needs an MXQP v1 or v2 header")
    if zlib.crc32(header[:60]) != int.from_bytes(header[60:], "little"):
        raise ValueError(f"MXQP header checksum mismatch in {name}")
    if int.from_bytes(header[48:56], "little") != pack.stat().st_size:
        raise ValueError(f"MXQP total size mismatch in {name}")
    return {"format": "mxqpack", "file": name, "version": version}


class AriesPack:
    """A published `.mxqpack` on the runtime's `PackLlmRunner`, verified before loading."""

    reusable = True

    def __init__(self, local: Path, device: str, context: int = CONTEXT):
        native = getattr(_core, "AriesPack", None)
        if native is None:
            raise RuntimeError("this build has no aries backend")
        self.pack, _ = pack_file(local)
        self.native = native(str(self.pack), device, context)
        self.text = None
        self.stream = None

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
        self.native.load_artifact(repo)
        if self.text is None:
            self.text = self.native.text()

    def prepare(self, messages: Messages) -> Prompt:
        ids = self.native.encode_chat(single_user(messages, "aries"))
        return Prompt(ids, self.native.eos(), self.native.context())

    def generate(
        self,
        tokens: list[int],
        stops: list[int],
        max_new: int,
        emit: Callable[[int], None],
    ) -> list[int]:
        self.stream = TextStream(self.text.decode)
        return self.native.generate(tokens, stops, max_new, emit)

    def decode_text(self, token: int) -> str:
        return self.stream.step(token)

    def flush_text(self) -> str:
        return self.stream.flush()

    def close(self) -> None:
        self.native.close()


def plugin() -> Plugin:
    def inventory(repo: str, mode: str, local: Path | None):
        if local is None:
            return ("mock:0",) if mode == "mock" else ()
        if not hasattr(_core, "AriesPack"):
            return ()
        if mode == "device":
            nodes = DEVICES.glob("aries[0-9]*")
            return tuple(sorted(str(p) for p in nodes if p.is_char_device()))
        return {"sim": ("cpu-sim:0",), "mock": ("mock:0",)}[mode]

    def session(repo: str, device: str, local: Path | None):
        if local is None:
            return Aries()
        return AriesPack(local, device)

    return Plugin(
        "aries",
        inventory,
        session,
        files=FILES,
        inspect_export=inspect_export,
        default_files=default_files,
        npu_work="attention, MLP and LM-head projections",
        host_work="embeddings, norms, RoPE, attention, activations, "
        "quantizing inputs and outputs, token selection",
    )
