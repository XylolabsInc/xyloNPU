# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

"""Run under the board's Python. Each request and reply is one JSON line."""

import importlib
import inspect
import json
import os
import sys
from contextlib import contextmanager, suppress
from pathlib import Path

LIMIT = 16 * 1024 * 1024
TEXT_ONLY_FLAG = ("QnnHtpMiniCPMV47", "QnnHtpUnlimitedOCR2")
IMAGE_METHODS = {
    "QnnHtpPaddleOCRVL": "generate_ocr",
    "QnnHtpGraniteDocling": "generate_doc",
}
IMAGE_REQUIRED = frozenset(IMAGE_METHODS)
DECODER_RUNNERS = ("Molmo3Qnn", "LocateAnythingQnn")
IMAGE_LIMITS = {
    "QnnHtpPaddleOCRVL": 96,
    "QnnHtpGraniteDocling": 96,
    "QnnHtpUnlimitedOCR2": 96,
    "QnnHtpQwen3VL": 64,
    "QnnHtpMiniCPMV47": 64,
    "QnnHtpLfm2VL": 48,
    "Molmo3Qnn": 128,
    "LocateAnythingQnn": 128,
}
AUDIO_LIMITS = {
    "QnnHtpQwen3ASR": 96,
    # Whisper's loop can return one more token than its max_new_tokens argument.
    "QnnHtpWhisper": 129,
}


def read_line(pipe):
    line = pipe.readline(LIMIT + 1)
    if not line:
        return None
    if len(line) > LIMIT or not line.endswith(b"\n"):
        raise ValueError("invalid QCS6490 worker line length")
    message = json.loads(line)
    if not isinstance(message, dict):
        raise TypeError("expected a QCS6490 worker object")
    return message


def encode_line(message):
    line = json.dumps(message).encode("ascii") + b"\n"
    if len(line) > LIMIT:
        raise ValueError("QCS6490 worker line exceeds the size limit")
    return line


def token_ids(ids):
    return isinstance(ids, list) and all(
        type(token) is int and 0 <= token < 2**32 for token in ids
    )


class Prepared(Exception):
    """Return from the runner's CLI when it hands prompt IDs to the model."""


class TokenizerTap:
    """Read the IDs at the runner's tokenizer boundary."""

    def __init__(self, tokenizer, media_ids=(), *, stop_before_prefill=True):
        self.tokenizer = tokenizer
        self.preparing = True
        self.prompt_ids = []
        self.media_ids = media_ids
        self.stop_before_prefill = stop_before_prefill
        self.output_ids = None

    def __getattr__(self, name):
        return getattr(self.tokenizer, name)

    def encode(self, *args, **kwargs):
        result = self.tokenizer.encode(*args, **kwargs)
        if self.preparing:
            self.prompt_ids.extend(result.ids)
            if self.media_ids:
                self.prompt_ids.extend(self.media_ids)
                self.media_ids = ()
            elif self.stop_before_prefill:
                raise Prepared
        return result

    def decode(self, ids, *args, **kwargs):
        self.output_ids = list(ids)
        return self.tokenizer.decode(ids, *args, **kwargs)


class Runner:
    def __init__(self, script, model_class, model_dir):
        sys.path.insert(0, str(script.parent))
        self.module = importlib.import_module(script.stem)
        self.construct = getattr(self.module, model_class)
        self.method = IMAGE_METHODS.get(model_class, "generate")
        self.model_dir = model_dir
        self.model = None
        self.call = None
        self.model_class = model_class
        self.discard()
        if model_class not in AUDIO_LIMITS:
            setattr(self.module, model_class, self.load)
            setattr(self, self.method, self.capture)

    def load(self, *args, **kwargs):
        if self.model is None:
            self.model = self.construct(*args, **kwargs)
        return self

    def __getattr__(self, name):
        return getattr(self.model, name)

    def discard(self):
        if self.call is not None and (image := self.call.arguments.get("img")) is not None:
            image.close()
        self.call = None
        self.stops = None
        self.tokenizer_tap = None
        self.vision = None
        self.transcript = None

    def prepare(self, prompt, system=None, image=None):
        # Let the exact revision's CLI choose the template, tokenizer and defaults.
        # The proxy intercepts only the call where the model receives the prompt.
        self.discard()
        self.image = image
        argv = sys.argv
        sys.argv = [
            self.module.__file__,
            "--model-dir",
            self.model_dir,
        ]
        if prompt or image is None or self.model_class in ("QnnHtpQwen3VL", "LocateAnythingQnn"):
            sys.argv.append(f"--prompt={prompt}")
        if system is not None:
            sys.argv.append(f"--system={system}")
        if image is not None:
            sys.argv.append(f"--image={image}")
        elif self.model_class in TEXT_ONLY_FLAG:
            sys.argv.append("--text-only")
        try:
            self.module.main()
        except Prepared:
            return self.prompt_ids, sorted(self.stops)
        finally:
            sys.argv = argv
        raise RuntimeError("runner did not prepare a text prompt")

    def capture(self, *args, **kwargs):
        run = getattr(self.model, self.method)
        self.call = inspect.signature(run).bind(*args, **kwargs)
        self.call.apply_defaults()
        fields = self.call.arguments
        self.prompt_ids = self.call.args[0]
        self.stops = fields.get("stop_ids")
        if self.model_class == "QnnHtpFlung":
            self.stops = {fields["end_id"]}
        elif self.model_class in (*TEXT_ONLY_FLAG, *IMAGE_REQUIRED, "QnnHtpLfm2VL"):
            self.capture_tokenizer_prompt()
        elif self.model_class in DECODER_RUNNERS:
            # The CLI passes text to these runners. Let generate reach its
            # decoder with the exact input IDs, then run it normally on request.
            def capture(ids, *args, **kwargs):
                self.prompt_ids = ids
                self.stops = self.model.eos_set
                raise Prepared

            self.model._run_decoder = capture
            try:
                with self.vision_once():
                    run(*self.call.args, **self.call.kwargs)
            finally:
                del self.model._run_decoder
        elif self.stops is None:
            eos = self.model.manifest["eos_token_id"]
            self.stops = eos if isinstance(eos, list) else [eos]
        raise Prepared

    @contextmanager
    def vision_once(self):
        # Prompt preparation can reach vision inference before the tokenizer or
        # decoder. Reuse those features when the admitted request runs.
        if self.image is None:
            yield
            return
        name = "encode_page" if self.model_class == "QnnHtpUnlimitedOCR2" else "encode_image"
        encode = getattr(self.model, name)

        def run(*args, **kwargs):
            if self.vision is None:
                self.vision = encode(*args, **kwargs)
            return self.vision

        setattr(self.model, name, run)
        try:
            yield
        finally:
            delattr(self.model, name)

    def capture_tokenizer_prompt(self):
        call = self.call
        in_model = self.model_class == "QnnHtpLfm2VL"
        image_ids = ()
        if self.image is not None:
            manifest = self.model.manifest
            count = next(
                manifest[key]
                for key in ("num_image_tokens", "num_visual_tokens", "per_page_image_tokens")
                if key in manifest
            )
            image_ids = [manifest["image_token_id"]] * count
        if in_model:
            self.stops = self.model.eos_ids
            self.tokenizer_tap = TokenizerTap(self.model.tok, image_ids)
            self.model.tok = self.tokenizer_tap
        else:
            self.stops = self.model.manifest["eos_token_id"]
            self.tokenizer_tap = TokenizerTap(call.arguments["tok"], image_ids)
            call.arguments["tok"] = self.tokenizer_tap
        try:
            with self.vision_once():
                getattr(self.model, self.method)(*call.args, **call.kwargs)
        finally:
            self.prompt_ids = self.tokenizer_tap.prompt_ids
            self.tokenizer_tap.preparing = False
            if in_model:
                self.model.tok = self.tokenizer_tap.tokenizer

    @contextmanager
    def audio_positions(self, tap):
        mel = self.module.qwen3_asr_log_mel

        def capture(*args, **kwargs):
            chunks, count = mel(*args, **kwargs)
            tap.media_ids = [self.model.audio_tok_id] * count
            return chunks, count

        self.module.qwen3_asr_log_mel = capture
        try:
            yield
        finally:
            self.module.qwen3_asr_log_mel = mel

    def prepare_audio(self, path, max_new):
        # The speech runners expose encoding and decoding as one operation.
        # Keep their result for generate and use the decoder IDs for usage.
        self.discard()
        self.load(Path(self.model_dir))
        model = self.model
        tap = TokenizerTap(model.tok, stop_before_prefill=False)
        model.tok = tap
        manifest = model.manifest
        try:
            if self.model_class == "QnnHtpQwen3ASR":
                with self.audio_positions(tap):
                    result = model.transcribe(Path(path), max_new_tokens=max_new)
                prompt = tap.prompt_ids
                stops = manifest["eos_token_id"]
                capacity = model.ctx - len(prompt) + 1
            else:
                prompt = [manifest["sot_id"]]
                if manifest.get("is_multilingual", True):
                    prompt.extend((manifest["lang_ids"]["en"], manifest["transcribe_id"]))
                prompt.append(manifest["notimestamps_id"])
                stops = [manifest["eos_id"]]
                capacity = model.past_len - len(prompt)
                result = model.transcribe(Path(path), max_new_tokens=max_new - 1)
        finally:
            model.tok = tap.tokenizer
        ids = tap.output_ids
        if not token_ids(ids) or len(ids) != result["gen_tokens"]:
            raise RuntimeError("speech runner did not return its transcript IDs")
        self.transcript = ids, len(ids) < min(max_new, capacity), result["text"]
        # Phased Qwen3-ASR can fail to reload QNN weights in the same process.
        reusable = self.model_class != "QnnHtpQwen3ASR" or not getattr(model, "phased", False)
        return prompt, stops, reusable

    def complete(self, max_new):
        try:
            return self._complete(max_new)
        finally:
            self.discard()

    def _complete(self, max_new):
        if self.transcript is not None:
            return self.transcript
        if self.call is None:
            raise RuntimeError("prepare a prompt before generation")
        call = self.call
        run = getattr(self.model, self.method)
        limit = "max_new_tokens" if "max_new_tokens" in call.arguments else "max_new"
        call.arguments[limit] = max_new
        in_model = self.model_class == "QnnHtpLfm2VL"
        if in_model:
            self.model.tok = self.tokenizer_tap
        try:
            if self.tokenizer_tap is not None or self.model_class in DECODER_RUNNERS:
                with self.vision_once():
                    result = run(*call.args, **call.kwargs)
            else:
                result = run(*call.args, **call.kwargs)
        finally:
            if in_model:
                self.model.tok = self.tokenizer_tap.tokenizer
        if self.tokenizer_tap is not None:
            ids = self.tokenizer_tap.output_ids
            if in_model:
                # This runner omits a stop reached after the first decode step.
                used = result[1]["n_in"] + len(ids) - 1
                stopped = len(ids) < max_new and used < self.model.ctx - 2 and ids[-1] not in self.stops
                return ids, stopped, result[0]
            if self.model_class in IMAGE_REQUIRED:
                stopped = (
                    len(ids) < max_new
                    and len(self.prompt_ids) + len(ids) <= self.model.past_len
                )
            else:
                stopped = result["generated_tokens"] > len(ids)
            return ids, stopped, result["text"]
        if self.model_class == "QnnHtpFlung":
            return result["reply_ids"], result["generated_tokens"] > result["reply_tokens"], None
        return result.get("gen_ids", result.get("generated_ids")), False, result.get("text")

    def close(self):
        # Some standalone CLIs close the model in a finally block.
        pass

    def shutdown(self):
        self.discard()
        close = getattr(self.model, "close", None)
        if close is not None:
            close()


def main():
    # Isolate the protocol from native library output and multiprocessing children.
    wire = os.fdopen(os.dup(sys.stdout.fileno()), "wb")
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    sys.stdout = sys.stderr
    runner = None
    try:
        while (request := read_line(sys.stdin.buffer)) is not None:
            kind = request.get("type")
            if kind == "load" and runner is None:
                script, model_class, model_dir = sys.argv[1:]
                runner = Runner(Path(script), model_class, model_dir)
                reply = {"type": "loaded"}
            elif kind == "prepare" and runner is not None:
                ids, stops = runner.prepare(request["prompt"], request["system"], request["image"])
                reply = {"type": "prepared", "ids": ids, "stops": stops}
            elif kind == "prepare_audio" and runner is not None:
                ids, stops, reusable = runner.prepare_audio(request["path"], request["max_new"])
                reply = {"type": "prepared", "ids": ids, "stops": stops, "reusable": reusable}
            elif kind == "generate" and runner is not None:
                ids, stopped, text = runner.complete(request["max_new"])
                reply = {"type": "generated", "ids": ids, "stopped": stopped, "text": text}
            elif kind == "discard" and runner is not None:
                runner.discard()
                reply = {"type": "discarded"}
            else:
                raise ValueError("unexpected QCS6490 request")
            wire.write(encode_line(reply))
            wire.flush()
    except (Exception, SystemExit) as error:  # noqa: BLE001 - report runner failures over IPC
        try:
            write_error = encode_line(
                {"type": "error", "message": f"{type(error).__name__}: {error}"}
            )
            wire.write(write_error)
            wire.flush()
        except OSError:
            pass
    finally:
        try:
            if runner is not None:
                runner.shutdown()
        finally:
            with suppress(OSError):
                wire.close()


if __name__ == "__main__":
    main()
