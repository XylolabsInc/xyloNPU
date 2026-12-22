# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

"""The IDs that the ARIES tokenizer test in `backends/aries/tests` expects."""

import json
import unittest
from pathlib import Path

DATA = Path(__file__).parent / "data" / "tokenizer_scripts.json"


class TokenizerScriptTests(unittest.TestCase):
    def test_stored_ids_equal_hugging_face_tokenizers(self):
        try:
            from tokenizers import Tokenizer
        except ImportError:
            self.skipTest("tokenizers is not installed")
        data = json.loads(DATA.read_text(encoding="utf-8"))
        for rule, regex in data["splits"].items():
            split = data["tokenizer"]["pre_tokenizer"]["pretokenizers"][0]
            split["pattern"]["Regex"] = regex
            tokenizer = Tokenizer.from_str(json.dumps(data["tokenizer"])).compile()
            for language, text in data["sentences"].items():
                with self.subTest(rule=rule, language=language):
                    self.assertEqual(
                        tokenizer.encode(text).ids, data["ids"][rule][language]
                    )
