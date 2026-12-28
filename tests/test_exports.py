# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from xylo_npu import Runtime
from xylo_npu.api import TextStream
from xylo_npu.exports import verify
from xylo_npu.templates import ChatTemplate


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class ExportTests(unittest.TestCase):
    def test_both_manifest_formats_are_checked(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "pack").mkdir()
            (root / "pack" / "dims.txt").write_bytes(b"1 2 3")
            (root / "a.bin").write_bytes(b"abc")
            files = [{"path": "pack/dims.txt", "size": 5, "sha256": sha(b"1 2 3")}]
            (root / "MANIFEST.json").write_text(json.dumps({"files": files}))
            verify(root, ["pack/dims.txt"])
            with self.assertRaisesRegex(ValueError, "not listed"):
                verify(root, ["a.bin"])
            (root / "pack" / "dims.txt").write_bytes(b"1 2 4")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                verify(root, ["pack/dims.txt"])
            (root / "MANIFEST.json").unlink()
            (root / "MANIFEST").write_text(
                f"{sha(b'abc')}  a.bin\n{sha(b'1 2 4')}  4  pack/dims.txt\n"
            )
            verify(root, ["a.bin"])
            with self.assertRaisesRegex(ValueError, "wrong size"):
                verify(root, ["pack/dims.txt"])

    def test_explicit_export_must_exist(self):
        runtime = Runtime(
            mode="mock", exports={"fixture/tiny-DEEPX": "/nonexistent/export"}
        )
        with self.assertRaises(FileNotFoundError):
            runtime.resolve("fixture/tiny-DEEPX")

    def test_text_stream_holds_back_partial_characters(self):
        pieces = {1: "안".encode()[:2], 2: "안".encode()[2:], 3: b"!"}
        stream = TextStream(
            lambda ids: b"".join(pieces[i] for i in ids).decode(errors="replace")
        )
        self.assertEqual([stream.step(i) for i in (1, 2, 3)], ["", "안", "!"])

    def test_chat_template_is_sandboxed(self):
        try:
            import jinja2  # noqa: F401
        except ImportError:
            self.skipTest("jinja2 is not installed")
        source = (
            "{{ bos_token }}{% for m in messages %}<{{ m.role }}>{{ m.content | tojson }}"
            "{% endfor %}{% if add_generation_prompt %}<assistant>{% endif %}"
        )
        template = ChatTemplate(source, "<s>")
        self.assertEqual(
            template.render([{"role": "user", "content": "é"}]),
            '<s><user>"é"<assistant>',
        )
        with self.assertRaisesRegex(ValueError, "chat template"):
            ChatTemplate("{% generation %}")
        marked = ChatTemplate(
            "{% for m in messages %}{% set text = m.content %}\n"
            "  {%- generation -%}\n  {% set text = text + '!' %}{{ text }}\n"
            "  {%- endgeneration %}\n{{ text }};{% endfor %}"
        )
        self.assertEqual(
            marked.render([{"role": "assistant", "content": "a"}] * 2), "a!a;a!a;"
        )
        try:
            leaked = ChatTemplate("{{ ''.__class__ }}").render([])
        except Exception:  # noqa: BLE001 - either refusal is acceptable
            leaked = ""
        self.assertEqual(leaked, "")
