# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

"""Sessions whose runtime owns the token loop, and models that stay loaded."""

import unittest

from xylo_npu import Runtime
from xylo_npu.api import Budget, Plugin, Prompt

REPO = "org/m-DEEPX"
OTHER = "org/n-DEEPX"
MESSAGES = [{"role": "user", "content": "hi"}]


class Stream:
    reusable = True

    def __init__(self, log, repo, script, placement):
        self.log, self.repo, self.script = log, repo, script
        self.kind = placement
        self.loaded = False

    def device(self):
        return "dx-m1", "card:0"

    def health(self):
        return True

    def placement(self):
        return self.kind

    def memory_budget(self, repo):
        return Budget(10, 5, 0, 1)

    def load_artifact(self, repo):
        if isinstance(self.script[0], BaseException):
            raise self.script[0]
        if not self.loaded:
            self.log.append(f"load {self.repo}")
        self.loaded = True

    def prepare(self, messages):
        if messages[0]["role"] == "system":
            raise ValueError("no system turn")
        return Prompt([1, 2], [9], 128)

    def generate(self, tokens, stops, max_new, emit):
        ids = []
        for token in self.script[:max_new]:
            if token is None:
                raise RuntimeError("device timeout")
            ids.append(token)
            if token in stops:
                break
            emit(token)
            self.log.append(f"after {token}")
        return ids

    def decode_text(self, token):
        return chr(96 + token)

    def close(self):
        self.log.append(f"close {self.repo}")


class StreamTests(unittest.TestCase):
    def runtime(self, script=(1, 2, 9), placement="hybrid", **options):
        self.log = []
        self.script = list(script)
        plugin = Plugin(
            "dx-m1",
            lambda repo, mode, local: ["card:0"],
            lambda repo, device, local: Stream(self.log, repo, self.script, placement),
            npu_work="projections",
            host_work="attention",
        )
        return Runtime(plugins=[plugin], mode="device", **options)

    def test_text_arrives_between_steps_and_ids_are_reported(self):
        runtime = self.runtime()
        reply = runtime.chat(
            REPO, MESSAGES, stream=lambda text: self.log.append(f"text {text}")
        )
        self.assertEqual(
            self.log,
            [f"load {REPO}", "text a", "after 1", "text b", "after 2", f"close {REPO}"],
        )
        self.assertEqual((reply.text, reply.finish_reason), ("ab", "stop"))
        self.assertEqual((reply.token_ids, reply.completion_tokens), ([1, 2, 9], 3))
        self.assertEqual(reply.placement, "hybrid")
        reply = runtime.chat(REPO, MESSAGES, max_new=2)
        self.assertEqual((reply.token_ids, reply.finish_reason), ([1, 2], "length"))

    def test_resolve_states_a_hybrid_split(self):
        info = self.runtime().inspect(REPO, require_device=True)
        self.assertEqual(
            (info["placement"], info["npu"], info["host"]),
            ("hybrid", "projections", "attention"),
        )
        self.assertNotIn("npu", self.runtime(placement="on_device").inspect(REPO))
        for placement in ("mock", "sim", "cpu"):
            with self.assertRaises(RuntimeError):
                self.runtime(placement=placement).chat(REPO, MESSAGES)
            self.assertEqual(self.log, [f"close {REPO}"])

    def test_a_kept_model_loads_once_and_leaves_for_another(self):
        runtime = self.runtime(keep_loaded=True)
        first = runtime.chat(REPO, MESSAGES)
        self.assertEqual(runtime.chat(REPO, MESSAGES), first)
        self.assertEqual([x for x in self.log if x[0] in "lc"], [f"load {REPO}"])
        runtime.chat(OTHER, MESSAGES)
        runtime.close()
        runtime.close()
        self.assertEqual(
            [x for x in self.log if x[0] in "lc"],
            [f"load {REPO}", f"close {REPO}", f"load {OTHER}", f"close {OTHER}"],
        )

    def test_refused_requests_and_lost_readers_keep_the_model(self):
        runtime = self.runtime(keep_loaded=True)
        runtime.chat(REPO, MESSAGES)

        def leave(text):
            raise BrokenPipeError("reader left")

        with self.assertRaisesRegex(BrokenPipeError, "reader left"):
            runtime.chat(REPO, MESSAGES, stream=leave)
        with self.assertRaisesRegex(ValueError, "no system turn"):
            runtime.chat(REPO, [{"role": "system", "content": "x"}])
        with self.assertRaisesRegex(ValueError, "exceeds context"):
            runtime.chat(REPO, MESSAGES, max_new=999)
        runtime.chat(REPO, MESSAGES)
        self.assertNotIn(f"close {REPO}", self.log)

    def test_a_failed_run_drops_the_model(self):
        for script, message in (
            ([1, None], "device timeout"),
            ([1], "1 IDs for a limit"),
            ([1, 2], "2 IDs for a limit"),
        ):
            runtime = self.runtime(script, keep_loaded=True)
            with self.assertRaisesRegex(RuntimeError, message):
                runtime.chat(REPO, MESSAGES)
            self.assertEqual(self.log[-1], f"close {REPO}")
            self.script[:] = [1, 9]
            self.assertEqual(runtime.chat(REPO, MESSAGES).text, "a")
            self.assertEqual(self.log.count(f"load {REPO}"), 2)

    def test_ctrl_c_during_a_run_releases_the_card(self):
        runtime = self.runtime(keep_loaded=True)

        def interrupt(text):
            raise KeyboardInterrupt

        with self.assertRaises(KeyboardInterrupt):
            runtime.chat(REPO, MESSAGES, stream=interrupt)
        self.assertEqual(self.log[-1], f"close {REPO}")

    def test_an_exit_during_the_load_is_not_an_error(self):
        for error in (KeyboardInterrupt(), SystemExit(143), ValueError("bad pack")):
            runtime = self.runtime([error], keep_loaded=True)
            with self.assertRaises(type(error)) as caught:
                runtime.chat(REPO, MESSAGES)
            self.assertIs(caught.exception, error)
            self.assertEqual(self.log, [f"close {REPO}"])
            self.assertIsNone(runtime._held)
        panic = type("PanicException", (BaseException,), {"__module__": "pyo3_runtime"})
        with self.assertRaisesRegex(RuntimeError, "panicked: index"):
            self.runtime([panic("index")], keep_loaded=True).chat(REPO, MESSAGES)
        self.assertEqual(self.log, [f"close {REPO}"])
        with self.assertRaisesRegex(RuntimeError, "KeyError: 'x'"):
            self.runtime([KeyError("x")]).chat(REPO, MESSAGES)

    def test_text_held_back_at_the_end_is_sent(self):
        class Cut(Stream):
            def decode_text(self, token):
                return ""

            def flush_text(self):
                return "\ufffd"

        log = []
        plugin = Plugin(
            "dx-m1",
            lambda repo, mode, local: ["card:0"],
            lambda repo, device, local: Cut(log, repo, [1, 9], "hybrid"),
        )
        chunks = []
        reply = Runtime(plugins=[plugin]).chat(REPO, MESSAGES, stream=chunks.append)
        self.assertEqual((reply.text, chunks), ("\ufffd", ["\ufffd"]))
