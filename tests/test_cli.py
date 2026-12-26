# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

import json
import signal
import subprocess
import unittest
from http.client import HTTPConnection
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit


class CliTests(unittest.TestCase):
    def invoke(self, *args, code=0):
        cli = subprocess.run(
            ["xylo-npu", *args, "--json"],
            input="",
            text=True,
            capture_output=True,
            timeout=120,
            check=False,
        )
        self.assertEqual(cli.returncode, code, cli.stderr)
        if code:
            self.assertEqual(cli.stdout, "")
            error = json.loads(cli.stderr)["error"]
            self.assertTrue(error["hint"])
            self.assertTrue(error["message"])
            return error["code"]
        return json.loads(cli.stdout)

    def test_offline_catalog_and_inventory(self):
        inventory = self.invoke("doctor", "--mock")
        devices = {row["backend"]: row["devices"] for row in inventory["backends"]}
        self.assertEqual(
            devices,
            {
                "ane": ["mock:0"],
                "aries": ["mock:0"],
                "dx-m1": ["mock:0"],
                "qcs6490": ["mock:0"],
                "tensix": [],
            },
        )
        for suffix, backend in [
            ("CoreML", "ane"),
            ("DEEPX", "dx-m1"),
            ("Mobilint-ARIES", "aries"),
            ("QC", "qcs6490"),
            ("Tenstorrent-Tensix", "tensix"),
            ("tt-model", "tensix"),
            ("Strata-tt-model", "tensix"),
        ]:
            repo = f"org/tiny-{suffix}"
            self.assertEqual(
                self.invoke("resolve", repo, "--catalog"),
                {"repo": repo, "backend": backend},
            )
        result = self.invoke("resolve", "fixture/tiny-DEEPX", "--mock")
        self.assertEqual(result["device"], "mock:0")
        self.assertGreater(result["budget"]["available"], 0)
        answer = self.invoke("run", "fixture/tiny-QC", "hi", "--mock")
        self.assertEqual(
            (answer["text"], answer["finish_reason"]), ("mock qcs6490", "stop")
        )

    def test_errors_are_one_json_object_and_no_partial_answer(self):
        repo = "fixture/tiny-QC"
        with TemporaryDirectory() as root:
            missing = root + "/missing"
            for args, expected in [
                (["resolve", "org/model-qc", "--mock"], "unsupported_suffix"),
                (["resolve", "org/model-DEEPX-QC"], "ambiguous_suffix"),
                (["resolve", "org/../model-QC"], "invalid_repo"),
                (["resolve", "org/model-tt-model", "--sim"], "unavailable"),
                (["doctor", repo, "--path", missing], "missing_artifact"),
                (["run", repo, "--mock", "--path", root], "missing_artifact"),
                (
                    ["run", repo, "--mock", "--path", "org/wrong-QC=" + missing],
                    "invalid_input",
                ),
                (["run", repo, "--mock", "--max-new", "0"], "invalid_input"),
                (["run", repo, "--mock", "--sim"], "invalid_input"),
                (
                    [
                        "serve",
                        "--model",
                        repo,
                        "--mock",
                        "--path",
                        repo + "=" + missing,
                    ],
                    "missing_artifact",
                ),
                (["serve", "--mock", "--port", "65536"], "invalid_input"),
            ]:
                with self.subTest(args=args):
                    self.assertEqual(self.invoke(*args, code=2), expected)

    def test_loopback_ready_record_and_stream(self):
        repo = "fixture/tiny-QC"
        with subprocess.Popen(
            ["xylo-npu", "serve", "--mock", "--model", repo, "--port", "0", "--json"],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        ) as child:
            try:
                ready = json.loads(child.stdout.readline())
                url = urlsplit(ready["url"])
                self.assertEqual((url.hostname, url.path), ("127.0.0.1", "/v1"))
                conn = HTTPConnection(url.hostname, url.port, timeout=120)
                self.addCleanup(conn.close)
                payload = {
                    "model": repo,
                    "messages": [{"role": "user", "content": "hello"}],
                    "stream": True,
                }
                conn.request(
                    "POST",
                    "/v1/chat/completions",
                    json.dumps(payload),
                    {"Content-Type": "application/json"},
                )
                response = conn.getresponse()
                self.assertEqual(response.status, 200)
                self.assertEqual(
                    response.headers.get_content_type(), "text/event-stream"
                )
                events = [
                    line.decode().removeprefix("data: ").strip()
                    for line in response
                    if line.strip()
                ]
                self.assertEqual(events.pop(), "[DONE]")
                frames = [json.loads(line) for line in events]
                self.assertEqual(
                    {f["object"] for f in frames}, {"chat.completion.chunk"}
                )
                self.assertEqual({f["model"] for f in frames}, {repo})
                choices = [f["choices"][0] for f in frames]
                self.assertEqual(choices[0]["delta"], {"role": "assistant"})
                self.assertEqual(
                    "".join(c["delta"].get("content", "") for c in choices),
                    "mock qcs6490",
                )
                self.assertEqual(
                    [c["finish_reason"] for c in choices if c["finish_reason"]],
                    ["stop"],
                )
            finally:
                child.terminate()
                child.communicate(timeout=120)

    def test_stop_signals_end_an_idle_server_but_nohup_is_kept(self):
        for number, prefix, code in (
            (signal.SIGTERM, [], 143),
            (signal.SIGHUP, [], 129),
            (signal.SIGHUP, ["nohup"], None),
        ):
            with (
                self.subTest(signal=number, prefix=prefix),
                subprocess.Popen(
                    [*prefix, "xylo-npu", "serve", "--mock", "--port", "0", "--json"],
                    text=True,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    # The test run itself may be under nohup.
                    preexec_fn=lambda: signal.signal(signal.SIGHUP, signal.SIG_DFL),  # noqa: PLW1509
                ) as child,
            ):
                try:
                    json.loads(child.stdout.readline())
                    child.send_signal(number)
                    if code is None:
                        with self.assertRaises(subprocess.TimeoutExpired):
                            child.wait(1)
                    else:
                        self.assertEqual(child.wait(120), code)
                finally:
                    child.kill()
