# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

"""Run under the board's Python. Each request and reply is one JSON line."""

import importlib
import inspect
import json
import os
import sys
from contextlib import suppress
from pathlib import Path

LIMIT = 16 * 1024 * 1024
TEXT_ONLY = ("QnnHtpMiniCPMV47", "QnnHtpUnlimitedOCR2")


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

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.preparing = True
        self.prompt_ids = None
        self.output_ids = None

    def __getattr__(self, name):
        return getattr(self.tokenizer, name)

    def encode(self, *args, **kwargs):
        result = self.tokenizer.encode(*args, **kwargs)
        if self.preparing:
            self.prompt_ids = result.ids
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
        self.model_dir = model_dir
        self.model = None
        self.call = None
        self.model_class = model_class
        self.stops = None
        self.tokenizer_tap = None
        setattr(self.module, model_class, self.load)

    def load(self, *args, **kwargs):
        if self.model is None:
            self.model = self.construct(*args, **kwargs)
        return self

    def __getattr__(self, name):
        return getattr(self.model, name)

    def prepare(self, prompt, system=None):
        # Let the exact revision's CLI choose the template, tokenizer and defaults.
        # The proxy intercepts only the call where the model receives the prompt.
        self.call = None
        self.stops = None
        self.tokenizer_tap = None
        argv = sys.argv
        sys.argv = [
            self.module.__file__,
            "--model-dir",
            self.model_dir,
            f"--prompt={prompt}",
        ]
        if system is not None:
            sys.argv.append(f"--system={system}")
        if self.model_class in TEXT_ONLY:
            sys.argv.append("--text-only")
        try:
            self.module.main()
        except Prepared:
            return self.prompt_ids, sorted(self.stops)
        finally:
            sys.argv = argv
        raise RuntimeError("runner did not prepare a text prompt")

    def generate(self, *args, **kwargs):
        self.call = inspect.signature(self.model.generate).bind(*args, **kwargs)
        self.call.apply_defaults()
        fields = self.call.arguments
        self.prompt_ids = self.call.args[0]
        self.stops = fields.get("stop_ids")
        if self.model_class == "QnnHtpFlung":
            self.stops = {fields["end_id"]}
        elif self.model_class in (*TEXT_ONLY, "QnnHtpLfm2VL"):
            self.capture_tokenizer_prompt()
        elif self.model_class in ("Molmo3Qnn", "LocateAnythingQnn"):
            # The CLI passes text to these runners. Let generate reach its
            # decoder with the exact input IDs, then run it normally on request.
            def capture(ids, *args, **kwargs):
                self.prompt_ids = ids
                self.stops = self.model.eos_set
                raise Prepared

            self.model._run_decoder = capture
            try:
                self.model.generate(*self.call.args, **self.call.kwargs)
            finally:
                del self.model._run_decoder
        elif self.stops is None:
            eos = self.model.manifest["eos_token_id"]
            self.stops = eos if isinstance(eos, list) else [eos]
        raise Prepared

    def capture_tokenizer_prompt(self):
        call = self.call
        in_model = self.model_class == "QnnHtpLfm2VL"
        if in_model:
            self.stops = self.model.eos_ids
            self.tokenizer_tap = TokenizerTap(self.model.tok)
            self.model.tok = self.tokenizer_tap
        else:
            self.stops = self.model.manifest["eos_token_id"]
            self.tokenizer_tap = TokenizerTap(call.arguments["tok"])
            call.arguments["tok"] = self.tokenizer_tap
        try:
            self.model.generate(*call.args, **call.kwargs)
        finally:
            self.prompt_ids = self.tokenizer_tap.prompt_ids
            self.tokenizer_tap.preparing = False
            if in_model:
                self.model.tok = self.tokenizer_tap.tokenizer

    def complete(self, max_new):
        if self.call is None:
            raise RuntimeError("prepare a prompt before generation")
        call, self.call = self.call, None
        limit = "max_new_tokens" if "max_new_tokens" in call.arguments else "max_new"
        call.arguments[limit] = max_new
        in_model = self.model_class == "QnnHtpLfm2VL"
        if in_model:
            self.model.tok = self.tokenizer_tap
        try:
            result = self.model.generate(*call.args, **call.kwargs)
        finally:
            if in_model:
                self.model.tok = self.tokenizer_tap.tokenizer
        if self.tokenizer_tap is not None:
            ids = self.tokenizer_tap.output_ids
            if in_model:
                # This runner omits a stop reached after the first decode step.
                used = result[1]["n_in"] + len(ids) - 1
                return ids, len(ids) < max_new and used < self.model.ctx - 2 and ids[-1] not in self.stops
            return ids, result["generated_tokens"] > len(ids)
        if self.model_class == "QnnHtpFlung":
            return result["reply_ids"], result["generated_tokens"] > result["reply_tokens"]
        return result.get("gen_ids", result.get("generated_ids")), False

    def close(self):
        # Some standalone CLIs close the model in a finally block.
        pass

    def shutdown(self):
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
                ids, stops = runner.prepare(request["prompt"], request["system"])
                reply = {"type": "prepared", "ids": ids, "stops": stops}
            elif kind == "generate" and runner is not None:
                ids, stopped = runner.complete(request["max_new"])
                reply = {"type": "generated", "ids": ids, "stopped": stopped}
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
