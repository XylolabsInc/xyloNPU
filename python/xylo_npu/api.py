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
    def placement(self) -> Literal["mock", "sim", "on_device"]: ...
    def memory_budget(self, repo: str) -> Budget: ...
    def load_artifact(self, repo: str) -> None: ...
    def prepare(self, messages: Messages) -> Prompt: ...
    def prefill(self, tokens: list[int], stops: list[int], max_new: int) -> int: ...
    def decode_step(self) -> int: ...
    def decode_text(self, token: int) -> str: ...
    def finish(self) -> None: ...
    def close(self) -> None: ...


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
