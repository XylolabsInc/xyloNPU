# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

import json
import os
import shutil
import socket
import struct
from contextlib import closing, contextmanager
from http.client import HTTPConnection, HTTPResponse
from pathlib import Path
from threading import Event
from time import sleep

import pytest
from test_ane import REPO, listening
from xylo_npu import Runtime
from xylo_npu.plugins import ane

CONTEXT, PREFILL, CACHE_BLOCK = 32, 4, 8
PROMPT = "a b c d e f g h i"


def export_path(variable):
    path = os.environ.get(variable)
    if not path:
        pytest.skip(f"set {variable} to the generated Core ML fixture on macOS")
    return Path(path)


@pytest.fixture
def compiled_cache(monkeypatch, tmp_path_factory):
    monkeypatch.setenv(
        "XYLO_NPU_ANE_CACHE", str(tmp_path_factory.getbasetemp() / "block-model-cache")
    )
    monkeypatch.setenv("XYLO_NPU_ANE_PLAN", "1")


@pytest.fixture
def cache_exports(compiled_cache):
    return (
        export_path("XYLO_NPU_ANE_BLOCKS_FIXTURE"),
        export_path("XYLO_NPU_ANE_CONTIGUOUS_FIXTURE"),
    )


@contextmanager
def loaded(root):
    model = ane.AneModel(root, ane.DEVICE)
    try:
        model.load_artifact(REPO)
        yield model
    finally:
        model.close()


def tokens(length, offset=0):
    return [2 + (index * 7 + offset) % 16 for index in range(length)]


def reply(model, ids, count):
    streamed = []
    result = model.generate(ids, [], count, streamed.append)
    assert result == streamed
    assert len(result) == count
    return result


def plans(stderr):
    return [
        entry
        for line in stderr.splitlines()
        if line.startswith("ane Core ML plan (CPU and Neural Engine) ")
        for entry in json.loads(line.split(") ", 1)[1])
    ]


def plan_keys(entries):
    return [(entry["part"], entry["function"], entry["phase"]) for entry in entries]


@pytest.mark.parametrize("export_index", [0, 1], ids=["blocks", "contiguous"])
def test_native_load_no_compute_plan_unless_asked(
    cache_exports, export_index, monkeypatch, capfd
):
    monkeypatch.delenv("XYLO_NPU_ANE_PLAN")
    with loaded(cache_exports[export_index]) as model:
        reply(model, [2], CONTEXT)
    assert "ane Core ML plan" not in capfd.readouterr().err


def test_native_blocks_match_every_border_and_context_end(cache_exports):
    with loaded(cache_exports[0]) as blocks, loaded(cache_exports[1]) as contiguous:
        # A decode in each slot after the prompt reaches all three borders and
        # writes slot 31. Each subsequent prompt ends around a border.
        for length in [1, 7, 8, 9, 15, 16, 17, 23, 24, 25, 31, 32]:
            ids = tokens(length)
            count = CONTEXT - length + 1
            assert reply(blocks, ids, count) == reply(contiguous, ids, count)
        streamed = []
        for length, count in [(32, 2), (33, 1)]:
            with pytest.raises(ValueError, match="exceeds ane context"):
                blocks.generate(tokens(length), [], count, streamed.append)
        assert not streamed


def test_native_blocks_load_only_needed_functions_and_report_once(cache_exports, capfd):
    with loaded(cache_exports[0]) as model:
        head = {(2, phase, phase) for phase in ("prefill", "decode")}
        assert set(plan_keys(plans(capfd.readouterr().err))) == head
        reply(model, [2], 1)
        first = [
            (part, function, phase)
            for part in range(2)
            for function, phase in [("init_state", "state"), ("prefill_8", "prefill")]
        ]
        assert sorted(plan_keys(plans(capfd.readouterr().err))) == sorted(first)
        reply(model, [2], CONTEXT)
        reply(model, tokens(CONTEXT), 1)
        reply(model, [2], CONTEXT)
        rest = plans(capfd.readouterr().err)
        expected = {
            (part, f"{phase}_{window}", phase)
            for part in range(2)
            for window in range(CACHE_BLOCK, CONTEXT + 1, CACHE_BLOCK)
            for phase in ("prefill", "decode")
        } - set(first)
        assert len(rest) == len(expected)
        assert set(plan_keys(rest)) == expected
        for entry in rest:
            if "unavailable" in entry:
                assert entry["unavailable"]
            else:
                assert entry["cpu"] + entry["neural_engine"] + entry["unknown"] > 0


def test_native_blocks_kept_model_loads_other_windows_in_background(
    cache_exports, capfd
):
    messages = [{"role": "user", "content": "a"}]
    with closing(Runtime(exports={REPO: cache_exports[1]})) as contiguous:
        expected = contiguous.chat(REPO, messages, max_new=CONTEXT).token_ids
    assert len(expected) == CONTEXT
    capfd.readouterr()
    with closing(
        Runtime(exports={REPO: cache_exports[0]}, keep_loaded=True)
    ) as runtime:
        runtime.chat(REPO, messages, max_new=1)
        errors = ""
        for _ in range(300):
            errors += capfd.readouterr().err
            if len(plans(errors)) == 20:
                break
            sleep(0.1)
        functions = plan_keys(plans(errors))
        assert len(functions) == len(set(functions)) == 20
        assert runtime.chat(REPO, messages, max_new=CONTEXT).token_ids == expected
        assert not plans(capfd.readouterr().err)


@pytest.mark.parametrize("count", [1, CONTEXT])
def test_native_blocks_close_while_windows_load(cache_exports, count):
    with loaded(cache_exports[0]) as model:
        expected = reply(model, [2], count)
    model = ane.AneModel(cache_exports[0], ane.DEVICE)
    model.kept = True
    try:
        model.load_artifact(REPO)
        assert reply(model, [2], count) == expected
    finally:
        model.close()


def test_native_blocks_budget_and_fresh_state_after_long_reply(cache_exports):
    with loaded(cache_exports[0]) as blocks, loaded(cache_exports[1]) as contiguous:
        budget = blocks.memory_budget(REPO)
        assert (
            budget.kv_cache == 2 * 2 * CONTEXT * 4 * 2
        )  # Parts, planes, slots, channels, FP16.
        workspace = CONTEXT * 4
        for index, part in enumerate(blocks.layout.parts):
            for _, pair in blocks.layout.function_groups(part):
                for function in pair:
                    workspace += sum(
                        (2 if tensor.role == "hidden" else 1) * tensor.nbytes()
                        for tensor in function.inputs
                    )
                    workspace += 2 * sum(tensor.nbytes() for tensor in function.outputs)
                    role = "token" if index == 2 else "hidden"
                    workspace += next(
                        t.nbytes() for t in function.outputs if t.role == role
                    )
        assert budget.workspace == workspace
        long = tokens(25)
        short = tokens(3, offset=9)
        assert reply(blocks, long, 8) == reply(contiguous, long, 8)
        sleep(5)
        assert reply(blocks, short, 30) == reply(contiguous, short, 30)


def test_native_blocks_alternates_windows_for_one_thousand_calls(cache_exports):
    # With two output tokens these requests take 2, 4, 6 and 8 predictions
    # per layer. The final prefill chunk starts in a different block each time.
    with loaded(cache_exports[0]) as blocks, loaded(cache_exports[1]) as contiguous:
        prompts = [
            tokens(window + 1, window) for window in range(0, CONTEXT, CACHE_BLOCK)
        ]
        assert (
            50 * sum((len(ids) + PREFILL - 1) // PREFILL + 1 for ids in prompts) == 1000
        )
        cases = [(ids, reply(contiguous, ids, 2)) for ids in prompts]
        for _ in range(50):
            for ids, expected in cases:
                assert reply(blocks, ids, 2) == expected


def test_native_blocks_without_factory_uses_full_decode(cache_exports, tmp_path, capfd):
    root = tmp_path / "no-factory"
    shutil.copytree(cache_exports[0], root)
    manifest_path = root / "ane.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for part in manifest["parts"][:-1]:
        del part["state_factory"]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with loaded(cache_exports[1]) as contiguous:
        expected = reply(contiguous, [2], 1)
    capfd.readouterr()
    with loaded(root) as blocks:
        assert reply(blocks, [2], 1) == expected
    assert set(plan_keys(plans(capfd.readouterr().err))) == {
        (2, "prefill", "prefill"),
        (2, "decode", "decode"),
        *((part, "prefill_8", "prefill") for part in range(2)),
        *((part, "decode_32", "decode") for part in range(2)),
    }


def test_native_blocks_client_leaves_mid_block(cache_exports, monkeypatch, capfd):
    with loaded(cache_exports[1]) as plain:
        expected = plain.text.tokenizer.decode(reply(plain, [2, 3, 4], 16))
    reached, disconnected = Event(), Event()
    decode_text = ane.AneModel.decode_text
    calls = 0

    def pause(model, token):
        nonlocal calls
        calls += 1
        if calls == 7:
            reached.set()
            assert disconnected.wait(10)
        return decode_text(model, token)

    monkeypatch.setattr(ane.AneModel, "decode_text", pause)
    runtime = Runtime(keep_loaded=True, exports={REPO: cache_exports[0]})
    headers = {"Content-Type": "application/json"}
    with listening(runtime) as port:
        sock = socket.create_connection(("127.0.0.1", port), timeout=60)
        response = HTTPResponse(sock)
        try:
            body = json.dumps(
                {
                    "model": REPO,
                    "messages": [{"role": "user", "content": PROMPT}],
                    "max_tokens": 23,
                    "stream": True,
                }
            ).encode()
            sock.sendall(
                b"POST /v1/chat/completions HTTP/1.0\r\nContent-Type: application/json\r\n"
                + f"Content-Length: {len(body)}\r\n\r\n".encode()
                + body
            )
            response.begin()
            assert response.status == 200
            assert response.readline().startswith(b"data: ")
            assert reached.wait(10)
            # Nine prompt slots and six decode writes put the client at slot 15,
            # after the next decode function has been requested.
            sock.setsockopt(
                socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0)
            )
        finally:
            response.close()
            sock.close()
            disconnected.set()
        second = HTTPConnection("127.0.0.1", port, timeout=60)
        try:
            second.request(
                "POST",
                "/v1/chat/completions",
                json.dumps(
                    {
                        "model": REPO,
                        "messages": [{"role": "user", "content": "a b c"}],
                        "max_tokens": 16,
                    }
                ),
                headers,
            )
            response = second.getresponse()
            assert response.status == 200
            (choice,) = json.load(response)["choices"]
            assert choice["message"]["content"] == expected
            assert choice["finish_reason"] == "length"
        finally:
            second.close()
    stderr = capfd.readouterr().err
    assert "BrokenPipeError" in stderr or "ConnectionResetError" in stderr
    keys = plan_keys(plans(stderr))
    assert keys.count((0, "init_state", "state")) == 1
    assert keys.count((0, "decode_24", "decode")) == 1


@pytest.mark.parametrize(
    ("fixture", "kind", "message"),
    [
        ("wrong-block-state", ValueError, "decode_16 needs the declared prefix"),
        ("wrong-factory-state", ValueError, "init_state needs the declared prefix"),
        ("missing-block-function", RuntimeError, "describe decode_16"),
    ],
)
def test_native_blocks_refuse_bad_compiled_functions(
    compiled_cache, fixture, kind, message
):
    root = export_path("XYLO_NPU_ANE_BLOCK_FAULT_FIXTURES") / fixture
    with pytest.raises(kind, match=message), loaded(root):
        pytest.fail("loaded an invalid cache-block fixture")
