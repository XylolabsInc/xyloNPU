# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

"""Loopback-only, single-request HTTP server for chat."""

import base64
import json
import re
import time
import uuid
from http.server import BaseHTTPRequestHandler, HTTPServer
from importlib.metadata import version

from . import Runtime

MOCK_MODELS = ("fixture/tiny-DEEPX", "fixture/tiny-Mobilint-ARIES")
FIELDS = {
    "messages",
    "model",
    "max_tokens",
    "max_completion_tokens",
    "stream",
    "temperature",
}
IMAGE_URL = re.compile(r"data:image/[a-zA-Z0-9.+-]+;base64,")


def _content_parts(messages):
    """Normalize OpenAI-style user parts to text and one media attachment."""
    if not isinstance(messages, list):
        return messages, {}
    normalized = []
    media = {}
    for message in messages:
        if not isinstance(message, dict) or not isinstance(message.get("content"), list):
            normalized.append(message)
            continue
        parts = message["content"]
        if message.get("role") != "user" or not parts:
            raise ValueError("expected content parts in a user message")
        text = []
        for part in parts:
            kind = part.get("type") if isinstance(part, dict) else None
            if kind == "text" and set(part) == {"type", "text"} and isinstance(part["text"], str):
                text.append(part["text"])
            elif kind == "image_url" and set(part) == {"type", "image_url"}:
                value = part["image_url"]
                if (
                    media
                    or not isinstance(value, dict)
                    or value.keys() - {"url", "detail"}
                    or value.get("detail", "auto") != "auto"
                    or not isinstance(value.get("url"), str)
                    or (header := IMAGE_URL.match(value["url"])) is None
                ):
                    raise ValueError("expected one image_url with a base64 image data URL")
                media["image"] = base64.b64decode(value["url"][header.end():], validate=True)
            elif kind == "input_audio" and set(part) == {"type", "input_audio"}:
                value = part["input_audio"]
                if (
                    media
                    or not isinstance(value, dict)
                    or set(value) != {"format", "data"}
                    or value["format"] != "wav"
                    or not isinstance(value["data"], str)
                ):
                    raise ValueError("expected one input_audio with base64 WAV data")
                media["audio"] = base64.b64decode(value["data"], validate=True)
            else:
                raise ValueError("unsupported content part")
        normalized.append({**message, "content": "".join(text)})
    if media:
        kind, data = next(iter(media.items()))
        if not data:
            raise ValueError(f"empty {kind} data")
        if len(normalized) != 1:
            raise ValueError(f"{kind} input takes a single user message")
    return normalized, media


def server(
    runtime: Runtime, models: list[str] | None = None, port: int = 8000
) -> HTTPServer:
    if type(port) is not int or not 0 <= port <= 65535:
        raise ValueError("port must be between 0 and 65535")
    allowed = tuple(
        models if models is not None else MOCK_MODELS if runtime.mode == "mock" else ()
    )
    if len(set(allowed)) != len(allowed):
        raise ValueError("duplicate --model")
    if not allowed:
        raise ValueError("specify a --model with an available device or use --mock")
    for model in allowed:
        runtime.resolve(model)

    class Handler(BaseHTTPRequestHandler):
        timeout = 10
        server_version = f"xylo-npu/{version('xylo-npu')}"

        def version_string(self):
            return self.server_version

        def _json(self, status, body):
            payload = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def _error(self, status, message):
            kind = "server_error" if status >= 500 else "invalid_request_error"
            self._json(status, {"error": {"message": message, "type": kind}})

        def do_GET(self):
            if self.path != "/v1/models":
                self._error(404, "unknown endpoint")
                return
            data = [
                {
                    "id": name,
                    "object": "model",
                    "created": 0,
                    "owned_by": name.split("/")[0],
                }
                for name in allowed
            ]
            self._json(200, {"object": "list", "data": data})

        def do_POST(self):
            if self.path != "/v1/chat/completions":
                self._error(404, "unknown endpoint")
                return
            self.started = False
            try:
                lengths = self.headers.get_all("Content-Length", [])
                length = int(lengths[0]) if len(lengths) == 1 else 0
                if not 0 < length <= 1024 * 1024 or "Transfer-Encoding" in self.headers:
                    raise ValueError("expected a fixed JSON body up to 1 MiB")
                raw = self.rfile.read(length)
                if len(raw) != length:
                    raise ValueError("incomplete request body")
                body = json.loads(raw.decode("utf-8"))
                if not isinstance(body, dict) or body.keys() - FIELDS:
                    raise ValueError("unsupported chat request fields")
                if body.get("model") not in allowed:
                    self._error(404, "model is not served")
                    return
                if (
                    type(body.get("stream", False)) is not bool
                    or type(body.get("temperature", 0)) not in (int, float)
                    or body.get("temperature", 0) != 0
                ):
                    raise ValueError("expected boolean stream and greedy decoding")
                if "max_tokens" in body and "max_completion_tokens" in body:
                    raise ValueError("supply one token limit")
                self._chat(body)
            except (ValueError, RecursionError) as error:
                if not self.started:
                    self._error(400, str(error))
            except (OSError, RuntimeError, OverflowError, TypeError) as error:
                self.log_error("%s: %s", type(error).__name__, error)
                # An incomplete stream has no [DONE]. Never send a second HTTP header.
                if not self.started:
                    self._error(503, "backend unavailable")

        def _chat(self, body):
            base = {
                "id": "chatcmpl-" + uuid.uuid4().hex,
                "created": int(time.time()),
                "model": body["model"],
            }

            def chunk(delta, reason=None):
                choice = {"index": 0, "delta": delta, "finish_reason": reason}
                data = {**base, "object": "chat.completion.chunk", "choices": [choice]}
                self.wfile.write(f"data: {json.dumps(data)}\n\n".encode())

            def send(text):
                if not self.started:
                    self.started = True
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()
                    chunk({"role": "assistant"})
                if text:
                    chunk({"content": text})

            stream = body.get("stream", False)
            messages, media = _content_parts(body.get("messages"))
            limit = body.get("max_completion_tokens", body.get("max_tokens"))
            if limit is None and body.keys() & {"max_tokens", "max_completion_tokens"}:
                raise ValueError("max_new must be a positive 32-bit integer")
            answer = runtime.chat(
                body["model"],
                messages,
                max_new=limit,
                stream=send if stream else None,
                **media,
            )
            if stream:
                send("")
                chunk({}, answer.finish_reason)
                self.wfile.write(b"data: [DONE]\n\n")
                return
            message = {"role": "assistant", "content": answer.text}
            choice = {
                "index": 0,
                "message": message,
                "finish_reason": answer.finish_reason,
            }
            usage = {
                "prompt_tokens": answer.prompt_tokens,
                "completion_tokens": answer.completion_tokens,
                "total_tokens": answer.prompt_tokens + answer.completion_tokens,
            }
            self._json(
                200,
                {
                    **base,
                    "object": "chat.completion",
                    "choices": [choice],
                    "usage": usage,
                },
            )

    return HTTPServer(("127.0.0.1", port), Handler)
