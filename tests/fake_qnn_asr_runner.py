# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

import argparse
import json
import wave
from pathlib import Path

from tokenizers import Tokenizer


def qwen3_asr_log_mel(samples):
    return samples, len(samples) // 2


class SpeechFixture:
    def __init__(self, model_dir):
        self.manifest = json.loads((model_dir / "manifest.json").read_text())
        self.past_len = self.manifest["past_len"]
        self.tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        if hasattr(self.tok, "compile"):
            self.tok = self.tok.compile()
        self.events = model_dir / "events"
        with self.events.open("a") as log:
            log.write("load\n")

    def read_audio(self, path):
        with self.events.open("a") as log:
            log.write("audio\n")
        with wave.open(str(path), "rb") as wav:
            return wav.readframes(wav.getnframes())

    def answer(self, samples, limit):
        ids = ([4, 5] if samples[0] else [5, 4])[:limit]
        return {"text": f"Transcript: {self.tok.decode(ids)}", "gen_tokens": len(ids)}


class QnnHtpQwen3ASR(SpeechFixture):
    audio_tok_id = 6
    phased = True

    def transcribe(self, wav_path, language=None, max_new_tokens=96):
        assert language is None
        self.ctx = self.manifest["ctx_len"]
        samples, n_valid = qwen3_asr_log_mel(self.read_audio(wav_path))
        ids = self.tok.encode("template").ids + [self.audio_tok_id] * n_valid
        ids += self.tok.encode("short").ids
        assert len(ids) <= self.ctx
        return self.answer(samples, max_new_tokens)


class QnnHtpWhisper(SpeechFixture):
    def transcribe(self, wav_path, language="en", max_new_tokens=128):
        assert language == "en"
        return self.answer(self.read_audio(wav_path), max_new_tokens + 1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--wav", type=Path, required=True)
    args = parser.parse_args()
    runners = {"qwen3_asr": QnnHtpQwen3ASR, "whisper": QnnHtpWhisper}
    name = json.loads((args.model_dir / "manifest.json").read_text())["arch"]
    print(json.dumps(runners[name](args.model_dir).transcribe(args.wav)))
