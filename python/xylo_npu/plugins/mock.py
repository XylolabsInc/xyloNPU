# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

"""Host fixtures for runtimes that return a complete sequence of selected IDs."""

from collections.abc import Iterator
from pathlib import Path
from typing import Literal

from ..api import Budget, Messages, Prompt, TextStream

EOS = 256


class MockSession:
    def __init__(self, name: str):
        self.name = name
        self.steps: Iterator[int] | None = None

    def device(self) -> tuple[str, str]:
        return self.name, "mock:0"

    def placement(self) -> Literal["mock"]:
        return "mock"

    def health(self) -> bool:
        return True

    def memory_budget(self, repo: str) -> Budget:
        return Budget(16384, 4096, 4096, 1024)  # fixture bytes

    def prepare(self, messages: Messages) -> Prompt:
        text = (
            "".join(f"<{m['role']}>\n{m['content']}\n" for m in messages)
            + "<assistant>\n"
        )
        return Prompt(list(text.encode("utf-8")), [EOS], 4096)

    def begin(self, ids: list[int], stops: list[int], max_new: int) -> int:
        if self.steps is not None or stops != [EOS] or not 0 < len(ids) <= max_new:
            raise RuntimeError("invalid mock generation")
        self.steps = iter(ids)
        return self.decode_step()

    def decode_step(self) -> int:
        if self.steps is None:
            raise RuntimeError("prefill required")
        return next(self.steps)

    def decode_text(self, token: int) -> str:
        return bytes([token]).decode("ascii")

    def finish(self) -> None:
        if self.steps is None or next(self.steps, None) is not None:
            raise RuntimeError("unexpected trailing IDs")

    def close(self) -> None:
        self.steps = None


class ExportText:
    """Template, tokenizer and incremental text for a local export's host side."""

    def __init__(self, directory: Path):
        try:
            from tokenizers import Tokenizer
        except ImportError as error:
            raise RuntimeError("local exports need the tokenizers package") from error
        from ..templates import ChatTemplate

        self.tokenizer = Tokenizer.from_file(
            str(directory / "tokenizer.json")
        ).compile()
        self.template = ChatTemplate.load(directory)
        self.stream = None

    def encode(self, text: str) -> list[int]:
        return list(self.tokenizer.encode(text, add_special_tokens=False).ids)

    def prompt(self, messages: Messages) -> list[int]:
        return self.encode(self.template.render(messages))

    def begin(self) -> None:
        self.stream = TextStream(
            lambda ids: self.tokenizer.decode(ids, skip_special_tokens=True)
        )

    def step(self, token: int) -> str:
        return self.stream.step(token)

    def flush(self) -> str:
        return self.stream.flush()
