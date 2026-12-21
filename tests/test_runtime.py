# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

import subprocess
import unittest
from unittest.mock import Mock, patch

from xylo_npu import Runtime
from xylo_npu.api import Budget, Plugin
from xylo_npu.plugins.dxm1 import DxM1
from xylo_npu.server import MOCK_MODELS

MESSAGES = [{"role": "user", "content": "안녕"}]


class RuntimeTests(unittest.TestCase):
    def test_cli_and_binding_stream_same_reply_for_both_plugins(self):
        runtime = Runtime(mode="mock")
        for repo, backend in zip(MOCK_MODELS, ("dx-m1", "aries"), strict=True):
            chunks = []
            answer = runtime.chat(repo, MESSAGES, stream=chunks.append)
            self.assertEqual(answer.backend, backend)
            self.assertEqual(answer.text, "mock " + backend)
            self.assertEqual(answer.text, "".join(chunks))
            self.assertEqual(answer.finish_reason, "stop")
            self.assertEqual(
                answer.prompt_tokens, len("<user>\n안녕\n<assistant>\n".encode())
            )
            self.assertEqual(answer.completion_tokens, len(chunks) + 1)
            cli = subprocess.run(
                ["xylo-npu", "run", repo, "--mock"],
                input="안녕",
                text=True,
                capture_output=True,
                check=True,
            )
            self.assertEqual(cli.stdout, answer.text + "\n")

    def test_first_token_is_generated_by_prefill(self):
        runtime = Runtime(mode="mock")
        for repo in MOCK_MODELS:
            result = runtime.chat(repo, MESSAGES, max_new=1)
            self.assertEqual((result.text, result.finish_reason), ("m", "length"))

    def test_no_probe_or_fallback(self):
        with patch("subprocess.Popen", side_effect=AssertionError("unexpected worker")):
            runtime = Runtime(mode="mock")
            with self.assertRaisesRegex(RuntimeError, "no available tensix"):
                runtime.chat("fixture/tiny-Tenstorrent-Tensix", MESSAGES)
            with self.assertRaises(ValueError):
                runtime.chat("fixture/tiny", MESSAGES)
            with self.assertRaisesRegex(RuntimeError, "not installed"):
                Runtime(mode="mock", plugins=[]).chat(MOCK_MODELS[0], MESSAGES)
            # Fixtures never stand in for a simulator or a device.
            for mode in ("sim", "device"):
                for repo in (*MOCK_MODELS, "fixture/tiny-QC"):
                    with self.assertRaisesRegex(RuntimeError, "no available"):
                        Runtime(mode=mode).chat(repo, MESSAGES)
            with self.assertRaises(ValueError):
                Runtime(mode="hybrid")

    def test_cli_resolves_each_suffix(self):
        for repo, backend in (
            ("fixture/tiny-DEEPX", "dx-m1"),
            ("fixture/tiny-Mobilint-ARIES", "aries"),
            ("fixture/tiny-QC", "qcs6490"),
        ):
            cli = subprocess.run(
                ["xylo-npu", "resolve", repo, "--mock"],
                text=True,
                capture_output=True,
                check=True,
            )
            self.assertEqual(cli.stdout, f"{backend}\tmock:0\t-\n")
        cli = subprocess.run(
            ["xylo-npu", "resolve", "fixture/tiny-DEEPX", "--sim"],
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(cli.returncode, 2)
        self.assertIn("no available dx-m1 device", cli.stderr)

    def test_validation_and_context(self):
        runtime = Runtime(mode="mock")
        for limit in (0, True, 1 << 32, 4096):
            with self.assertRaises(ValueError):
                runtime.chat(MOCK_MODELS[0], MESSAGES, max_new=limit)
        for messages in ([], [{"content": "x"}], [{"role": "user", "content": [1]}]):
            with self.assertRaises(ValueError):
                runtime.chat(MOCK_MODELS[0], messages)

    def injected(self, session):
        plugin = Plugin(
            "dx-m1",
            lambda repo, mode, local: ["mock:0"],
            lambda repo, device, local: session,
        )
        return Runtime(plugins=[plugin], mode="mock")

    def test_admission_fails_before_load_and_closes(self):
        for method, value in (
            ("placement", "hybrid"),
            ("placement", "on_device"),
            ("placement", "sim"),
            ("health", False),
            ("device", ("aries", "mock:0")),
            ("memory_budget", Budget(10, 9, 1, 1)),
        ):
            session = Mock(wraps=DxM1())
            getattr(session, method).return_value = value
            with self.assertRaises(RuntimeError):
                self.injected(session).chat(MOCK_MODELS[0], MESSAGES)
            session.load_artifact.assert_not_called()
            session.close.assert_called_once()

    def test_sink_failure_closes_session_before_next_request(self):
        session = DxM1()
        runtime = self.injected(session)
        with self.assertRaisesRegex(RuntimeError, "disconnect"):
            runtime.chat(
                MOCK_MODELS[0], MESSAGES, stream=Mock(side_effect=OSError("disconnect"))
            )
        self.assertIsNone(session.model)
        self.assertEqual(runtime.chat(MOCK_MODELS[0], MESSAGES).text, "mock dx-m1")
