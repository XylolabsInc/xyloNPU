# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

"""Standalone protocol fixture. It cannot import or launch the real worker.

`FAKE_LOAD` holds the expected `load` fields as JSON, `FAKE_SIMULATOR=1` reports a
simulated device, `FAKE_KERNELS` is the expected `TENSIX_KERNELS` value, and
`FAKE_LOAD_ERROR` answers `load` with that error message."""

import json
import os
import sys
from pathlib import Path


def recv(kind):
    size = int.from_bytes(sys.stdin.buffer.read(4), "little")
    frame = json.loads(sys.stdin.buffer.read(size))
    got = frame.pop("type")
    if got == "exit" and kind != "exit":
        # Like the worker, release everything and exit cleanly between requests.
        (Path(__file__).parent / "exited").touch()
        sys.exit(0)
    assert got == kind, frame
    return frame


def send(frame_type, **fields):
    data = json.dumps({"type": frame_type, **fields}).encode()
    sys.stdout.buffer.write(len(data).to_bytes(4, "little") + data)
    sys.stdout.buffer.flush()


if __name__ == "__main__":
    assert sys.argv[1:] == ["-m", "tensix_runner.serve_worker"]
    assert os.environ.get("TENSIX_KERNELS") == os.environ.get("FAKE_KERNELS")
    assert recv("hello") == {"proto": 1}
    send("hello", proto=1, tensix_runner="fake", ttnn=None, features=[], device=None)
    root = Path(__file__).parent
    load = recv("load")
    assert load == json.loads(os.environ["FAKE_LOAD"]), load
    if os.environ.get("FAKE_LOAD_ERROR"):
        send("error", kind="load", msg=os.environ["FAKE_LOAD_ERROR"])
        recv("load")
    simulator = os.environ.get("FAKE_SIMULATOR") == "1"
    device = {
        "arch": "blackhole",
        "grid": [13, 10],
        "dram_banks": 8,
        "l1_bytes": 1,
        "simulator": simulator,
    }
    send(
        "loaded", family="fixture", max_seq=load["max_seq"], seconds=0.0, device=device
    )
    request = recv("render")
    messages = request["messages"]
    send("rendered", text="think" if request["think"] else "rendered")
    assert recv("encode")["text"] in ("rendered", "think")
    send("encoded", ids=[7, 8])
    generate = recv("generate")
    assert generate == {
        "tokens": [7, 8],
        "stop_ids": [2],
        "max_new": generate["max_new"],
        "id": "1",
    }
    if messages[0]["content"] == "wrong-id":
        send("token", id="other", t=0)
        assert recv("cancel") == {"id": "1"}
    else:
        tokens = [0, 1, 2][: generate["max_new"]]
        for token in tokens:
            send("token", id="1", t=token)
        reason = "stop" if tokens[-1] == 2 else "length"
        send(
            "done",
            id="1",
            reason=reason,
            n_prompt=2,
            n_new=len(tokens),
            prefill_s=0,
            decode_s=0,
            cpu_s=0,
        )
    assert recv("exit") == {}
    (root / "exited").touch()
