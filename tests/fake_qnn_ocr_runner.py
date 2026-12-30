# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

import argparse
import json
from pathlib import Path

from tokenizers import Tokenizer


class QnnHtpPaddleOCRVL:
    def __init__(self, model_dir):
        self.manifest = json.loads((model_dir / "manifest.json").read_text())
        self.past_len = self.manifest["past_len"]
        self.events = model_dir / "events"
        self.events.write_text("load\n")

    def encode_image(self, img):
        with self.events.open("a") as log:
            log.write("vision\n")
        return img.read()

    def generate_ocr(self, tok, img, prompt="OCR:", max_new=64):
        pixels = self.encode_image(img)
        pre = tok.encode("template").ids
        post = tok.encode(prompt).ids
        ids = pre + [self.manifest["image_token_id"]] * 2 + post
        assert len(ids) <= self.past_len
        generated = [4, 2] if pixels == b"page one" else [5, 2]
        out = [token for token in generated[:max_new] if token != 2]
        return {"text": f"<doc>{tok.decode(out)}</doc>", "prompt_tokens": len(ids)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--prompt", default="OCR:")
    parser.add_argument("--max-new", type=int, default=64)
    args = parser.parse_args()
    model = QnnHtpPaddleOCRVL(args.model_dir)
    tok = Tokenizer.from_file(str(args.model_dir / "tokenizer.json"))
    if hasattr(tok, "compile"):
        tok = tok.compile()
    img = args.image.open("rb")
    result = model.generate_ocr(tok, img, args.prompt, args.max_new)
    img.close()
    print(json.dumps(result))


if __name__ == "__main__":
    main()
