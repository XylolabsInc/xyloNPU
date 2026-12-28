# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

"""Render an export's Hugging Face chat template in a sandbox."""

import json
from datetime import datetime
from pathlib import Path

from .api import Messages


def _token(value) -> str:
    if isinstance(value, dict):
        return value.get("content", "")
    return value or ""


class ChatTemplate:
    def __init__(self, source: str, bos: str = "", eos: str = ""):
        try:
            from jinja2.exceptions import TemplateError
            from jinja2.ext import Extension, loopcontrols
            from jinja2.nodes import Scope
            from jinja2.sandbox import ImmutableSandboxedEnvironment
        except ImportError as error:
            raise RuntimeError("chat templates need the jinja2 package") from error

        self.error = TemplateError

        class Generation(Extension):
            """Transformers marks the assistant's text for training with this block. In a prompt it
            changes nothing."""

            tags = frozenset({"generation"})

            def parse(self, parser):
                line = next(parser.stream).lineno
                body = parser.parse_statements(
                    ("name:endgeneration",), drop_needle=True
                )
                return Scope(body, lineno=line)

        def fail(message):
            raise TemplateError(message)

        env = ImmutableSandboxedEnvironment(
            trim_blocks=True, lstrip_blocks=True, extensions=[Generation, loopcontrols]
        )
        env.filters["tojson"] = lambda value, indent=None: json.dumps(
            value, ensure_ascii=False, indent=indent
        )
        env.globals["raise_exception"] = fail
        env.globals["strftime_now"] = lambda fmt: datetime.now().strftime(fmt)
        try:
            self.template = env.from_string(source)
        except TemplateError as error:
            raise ValueError(f"chat template: {error}") from error
        self.bos, self.eos = bos, eos

    @classmethod
    def load(cls, directory: Path) -> ChatTemplate:
        """Read `tokenizer_config.json`, or `chat_template.jinja` beside it."""
        config = json.loads((directory / "tokenizer_config.json").read_text())
        source = config.get("chat_template")
        if isinstance(source, list):
            source = next(
                (t["template"] for t in source if t.get("name") == "default"), None
            )
        if source is None and (directory / "chat_template.jinja").is_file():
            source = (directory / "chat_template.jinja").read_text()
        if isinstance(source, str):
            bos, eos = config.get("bos_token"), config.get("eos_token")
            return cls(source, _token(bos), _token(eos))
        raise ValueError(f"{directory} has no chat template")

    def render(self, messages: Messages) -> str:
        """Render with reasoning off, for templates that have the switch."""
        try:
            return self.template.render(
                messages=messages,
                add_generation_prompt=True,
                enable_thinking=False,
                bos_token=self.bos,
                eos_token=self.eos,
            )
        except self.error as error:
            raise ValueError(f"chat template: {error}") from error
