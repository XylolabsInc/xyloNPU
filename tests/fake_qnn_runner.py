# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

import argparse
import json
import os
from pathlib import Path

from qnn_llm_lib import TEMPLATE
from tokenizers import Tokenizer


class QnnHtpLLM:
    def __init__(self, model_dir, *, use_cpu):
        assert not use_cpu
        self.manifest = json.loads((model_dir / "manifest.json").read_text())
        self.events = model_dir / "events"
        with self.events.open("a") as log:
            log.write("load\n")
        os.write(1, b"native runner output\n")

    def generate(self, ids, max_new_tokens=64, stop_ids=None):
        assert ids[0] == TEMPLATE
        assert stop_ids == {2}
        answer = [5] if ids[-1] == 6 else [4, 2]
        return {"gen_ids": answer[:max_new_tokens]}

    def close(self):
        with self.events.open("a") as log:
            log.write("close\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--system")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    args = parser.parse_args()
    model = QnnHtpLLM(args.model_dir, use_cpu=args.cpu)
    try:
        tokenizer = Tokenizer.from_file(str(args.model_dir / "tokenizer.json"))
        if hasattr(tokenizer, "compile"):
            tokenizer = tokenizer.compile()
        ids = tokenizer.encode(f"template {args.system or 'default'} {args.prompt}").ids
        result = model.generate(ids, max_new_tokens=args.max_new_tokens, stop_ids={2})
        print(json.dumps({"prompt_ids": ids, **result}))
    finally:
        model.close()


if __name__ == "__main__":
    main()
