# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

"""Version 1 of the plugin API. Discovery and session construction are metadata-only."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, NamedTuple, Protocol

type Mode = Literal["mock", "sim", "device"]
MODES = ("mock", "sim", "device")


class Budget(NamedTuple):
    available: int
    packed_weights: int
    kv_cache: int
    workspace: int


class Prompt(NamedTuple):
    tokens: list[int]
    stops: list[int]
    context: int


type Messages = list[dict[str, str]]


class Session(Protocol):
    def device(self) -> tuple[str, str]: ...
    def health(self) -> bool: ...
    def placement(self) -> Literal["mock", "sim", "on_device", "hybrid"]: ...
    def memory_budget(self, repo: str) -> Budget: ...
    def load_artifact(self, repo: str) -> None: ...
    def prepare(self, messages: Messages) -> Prompt: ...
    def prefill(self, tokens: list[int], stops: list[int], max_new: int) -> int: ...
    def decode_step(self) -> int: ...
    def decode_text(self, token: int) -> str: ...

    # Optional: `flush_text(self) -> str` returns text held back at the end of a reply.
    def finish(self) -> None: ...
    def close(self) -> None: ...


class StreamSession(Protocol):
    """A session whose runtime owns the token loop has `generate` in place of `prefill`,
    `decode_step` and `finish`. It calls `emit` with each selected ID except a stop ID, returns
    every selected ID, and lets an exception from `emit` end the generation. With `reusable`,
    a second `load_artifact` keeps the loaded model and `generate` starts from an empty cache.
    The runtime calls an optional `prepare_to_keep` method before the first load when it
    will keep the model between chats. Set `allow_short_generation` if the backend can
    enforce its own generation limit. Set `finished_without_stop_id` after generation
    if the runner stopped on an ID that it strips from its output."""

    reusable: bool

    def generate(
        self,
        tokens: list[int],
        stops: list[int],
        max_new: int,
        emit: Callable[[int], None],
    ) -> list[int]: ...


@dataclass(frozen=True)
class Files:
    """Hub patterns for the files an adapter reads from a local export."""

    allow: tuple[str, ...]
    ignore: tuple[str, ...] = ()


@dataclass(frozen=True)
class Plugin:
    """`inventory` and `session` receive the request mode or device ID, and the local
    export directory or file the runtime found for the repo, if any."""

    name: str
    inventory: Callable[[str, Mode, Path | None], Sequence[str]]
    session: Callable[[str, str, Path | None], Session]
    suffixes: tuple[str, ...] = ()
    files: Files | None = None
    # Validate local files without a native extension or a worker. A full check
    # includes artifacts that the metadata-only mock does not consume.
    inspect_export: Callable[[str, Path, bool], dict] | None = None
    # Name the files `fetch` downloads by default, given a directory with only the manifest.
    default_files: Callable[[Path], tuple[str, ...]] | None = None
    # For hybrid placement: what each side computes, for the CLI to print.
    npu_work: str | None = None
    host_work: str | None = None
    fetch_manifest: tuple[str, ...] = ("MANIFEST", "MANIFEST.json")
    unavailable_reason: Callable[[Mode], str | None] | None = None
    # Optional manifest-driven fetch with literal filenames.
    fetch_files: (
        Callable[[str, Sequence[str] | None, str | None, Path | None], Path] | None
    ) = None


def unavailable(name: str, *suffixes: str) -> Plugin:
    def refuse(repo: str, device: str, local: Path | None) -> Session:
        raise RuntimeError(f"{name} is unavailable")

    return Plugin(name, lambda repo, mode, local: (), refuse, suffixes)


def single_user(messages: Messages, backend: str) -> str:
    """The runtimes that format their own template take one user turn."""
    if len(messages) != 1 or messages[0]["role"] != "user":
        raise ValueError(f"{backend} takes exactly one user message")
    return messages[0]["content"]


class TextStream:
    """Emit the text a growing ID sequence adds, holding back an incomplete character."""

    def __init__(self, decode: Callable[[list[int]], str]):
        self.decode = decode
        self.ids: list[int] = []
        self.sent = 0

    def step(self, token: int) -> str:
        self.ids.append(token)
        text = self.decode(self.ids)
        if text.endswith("�"):
            return ""
        new, self.sent = text[self.sent :], len(text)
        return new

    def flush(self) -> str:
        """What is still held back when the IDs end inside a character."""
        text = self.decode(self.ids) if self.ids else ""
        new, self.sent = text[self.sent :], len(text)
        return new
