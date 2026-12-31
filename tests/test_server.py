# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

import json
import unittest
from http.client import HTTPConnection
from importlib.metadata import version
from threading import Thread

from xylo_npu import Runtime
from xylo_npu.server import MOCK_MODELS, server


class ChatTests(unittest.TestCase):
    def setUp(self):
        httpd = server(Runtime(mode="mock"), port=0)
        thread = Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.02})
        thread.start()
        self.addCleanup(httpd.server_close)
        self.addCleanup(thread.join)
        self.addCleanup(httpd.shutdown)
        self.address = httpd.server_address
        self.payload = {
            "model": MOCK_MODELS[0],
            "messages": [{"role": "user", "content": "hi"}],
        }

    def request(self, path="/v1/chat/completions", body=None):
        conn = HTTPConnection(*self.address, timeout=120)
        try:
            if body is None:
                conn.request("GET", path)
            else:
                conn.request(
                    "POST", path, json.dumps(body), {"Content-Type": "application/json"}
                )
            response = conn.getresponse()
            self.assertEqual(response.headers["Server"], f"xylo-npu/{version('xylo-npu')}")
            data = response.read().decode()
            if response.headers.get_content_type() == "application/json":
                data = json.loads(data)
            return response.status, data
        finally:
            conn.close()

    def test_models_and_completion(self):
        code, body = self.request("/v1/models")
        self.assertEqual(code, 200)
        self.assertEqual([m["id"] for m in body["data"]], list(MOCK_MODELS))
        code, body = self.request(body=self.payload)
        self.assertEqual((code, body["object"]), (200, "chat.completion"))
        self.assertEqual(body["choices"][0]["message"]["content"], "mock dx-m1")
        self.assertEqual(body["choices"][0]["finish_reason"], "stop")
        self.assertEqual(body["usage"]["completion_tokens"], 11)

    def test_stream_finishes_once(self):
        code, body = self.request(
            body={
                **self.payload,
                "model": MOCK_MODELS[1],
                "stream": True,
                "max_completion_tokens": 6,
            }
        )
        self.assertEqual(code, 200)
        frames = [line.removeprefix("data: ") for line in body.strip().split("\n\n")]
        self.assertEqual(frames.pop(), "[DONE]")
        chunks = [json.loads(frame) for frame in frames]
        self.assertEqual(len({c["id"] for c in chunks}), 1)
        choices = [c["choices"][0] for c in chunks]
        self.assertEqual(choices[0]["delta"], {"role": "assistant"})
        self.assertEqual(
            "".join(c["delta"].get("content", "") for c in choices), "mock n"
        )
        self.assertEqual(choices[-1]["finish_reason"], "length")

    def test_bad_request_never_starts_stream(self):
        for patch, status in [
            ({"model": "other/tiny-QC"}, 404),
            ({"messages": []}, 400),
            ({"temperature": 0.5}, 400),
            ({"temperature": False}, 400),
            ({"max_tokens": True}, 400),
            ({"max_tokens": None}, 400),
            ({"max_tokens": 2, "max_completion_tokens": 3}, 400),
            ({"tools": []}, 400),
        ]:
            code, body = self.request(body={**self.payload, "stream": True, **patch})
            self.assertEqual(code, status)
            self.assertIn("error", body)

    def test_refuses_image_paths_urls_and_text_only_backend(self):
        for url in ("file:///tmp/image.png", "https://example.com/image.png",
                    "data:image/png;base64,%%%", "data:image/png;base64,YWJj"):
            status, body = self.request(body={
                **self.payload,
                "messages": [{
                    "role": "user",
                    "content": [{"type": "image_url", "image_url": {"url": url}}],
                }],
                "stream": True,
            })
            self.assertEqual(status, 400)
            self.assertIn("error", body)

    def test_refuses_invalid_audio_and_audio_on_text_only_backend(self):
        for format_, data, error in (
            ("mp3", "YWJj", "expected one input_audio"),
            ("wav", "", "empty audio data"),
            ("wav", "%%%", "base64"),
            ("wav", "YWJj", "does not accept audio input"),
        ):
            status, body = self.request(body={
                **self.payload,
                "messages": [{
                    "role": "user",
                    "content": [{"type": "input_audio", "input_audio": {"format": format_, "data": data}}],
                }],
            })
            self.assertEqual(status, 400)
            self.assertIn(error, str(body))
