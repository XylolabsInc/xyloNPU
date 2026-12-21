# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Late binding of tensor storage to content-addressed graphs."""

import hashlib
import json
import math
import os
import shutil
import struct
import subprocess
import tempfile
from collections import OrderedDict
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

import numpy as np

from .match import Plan


def tool(name):
    path = shutil.which(name)
    if not path:
        raise FileNotFoundError(f"{name} is required on PATH")
    return Path(path).resolve()


def run(*args):
    command = [tool(args[0]), *args[1:]]
    result = subprocess.run(command, text=True, capture_output=True, timeout=180)
    if result.returncode:
        raise RuntimeError(f"{args[0]} exited {result.returncode}: {result.stderr or result.stdout}")
    return result.stdout


@lru_cache(maxsize=16)
def fingerprint(path, size, mtime_ns, inode):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def digest(path):
    st = path.stat()
    return fingerprint(path, st.st_size, st.st_mtime_ns, st.st_ino)


def lanes(n):
    return (n + 63) // 64 * 64


def fits(device, p: Plan):
    """Bound a single graph including padded weights, arena and host I/O."""
    if device == "ARIES":
        return p.k * p.kernel**2 <= 15360 and p.n <= 8192 and p.m <= 16384
    c, n = lanes(p.k), lanes(p.n)
    pixels = p.height * p.width or p.m
    arena = 16 * pixels * (c + n) + 4 * c * n * p.kernel**2 + (64 << 20)
    return arena <= 7 << 29 and max(c, n) <= 4096 and max(p.height, p.width or p.m) <= 1024


def onnx_bytes(x_shape, w, bias, pad, relu):
    from onnx import TensorProto, helper as h, numpy_helper as nh

    def io(name, shape):
        return h.make_tensor_value_info(name, TensorProto.FLOAT, shape)

    out = "pre" if relu else "y"
    if w.ndim == 2:
        op, attrs = "Gemm", {"transB": 1}
        y_shape = (x_shape[0], len(w))
    else:
        op = "Conv"
        attrs = {"kernel_shape": list(w.shape[-2:]), "pads": [pad] * 4, "strides": [1, 1]}
        y_shape = (1, len(w), *(a + 2 * pad - w.shape[-1] + 1 for a in x_shape[-2:]))
    nodes = [h.make_node(op, ["x", "w", "b"], [out], name="projection", **attrs)]
    if relu:
        nodes.append(h.make_node("Relu", [out], ["y"], name="activation"))
    graph = h.make_graph(
        nodes,
        "xylo",
        [io("x", x_shape)],
        [io("y", y_shape)],
        [nh.from_array(w, "w"), nh.from_array(bias, "b")],
        value_info=[io("pre", y_shape)] if relu else [],
    )
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 13)], ir_version=8)
    return model.SerializeToString(deterministic=True)


def compile_aries(directory, p, w, b, bound):
    model = directory / "model.onnx"
    shape = (1, p.k, p.height, p.width) if p.height else (p.m, p.k)
    model.write_bytes(onnx_bytes(shape, w, b, p.pad, p.relu))
    pack = directory / "model.mxqpack"
    summary = directory / "summary.json"
    run(
        "mxcc",
        "compile-onnx-pack",
        model,
        "-o",
        pack,
        "--bits",
        "8",
        "--weights",
        "mse",
        "--mode",
        "single",
        "--calib-samples",
        str(max(1, math.ceil(32 / p.m))),
        "--out-headroom",
        "1.8",
        "--json-out",
        summary,
    )
    info = json.loads(summary.read_text())
    if info["npu_subgraphs"] != 1 or info["bits"] != 8 or info["npu_macs"] != p.m * p.n * p.k * p.kernel**2:
        raise RuntimeError("mxcc did not lower the full W8 projection")
    run("mxcc", "inspect-bundle", pack, "--verify")
    # Read the one uncompressed subgraph from the MXQP v2 table.
    data = pack.read_bytes()
    if data[:6] != b"MXQP\x02\x00":
        raise RuntimeError("unexpected bundle format")
    count, toc = struct.unpack_from("<IQ", data, 28)
    entries = [struct.unpack_from("<HHQQ", data, toc + 72 * i + 4) for i in range(count)]
    graphs = [(offset, size) for kind, codec, offset, size in entries if kind == codec == 0]
    if len(graphs) != 1:
        raise RuntimeError("expected a single uncompressed MXQ")
    offset, size = graphs[0]
    subgraph = directory / "projection.mxq"
    subgraph.write_bytes(data[offset : offset + size])
    run("mxcc", "validate", subgraph)
    return pack


def dx_shape(p):
    return (1, lanes(p.k), p.height or 1, p.width or p.m)


def compile_dx(directory, p, w, b, bound):
    # One position per row makes the entire Linear + bias + ReLU one CNN graph.
    c, n = lanes(p.k), lanes(p.n)
    weights = np.zeros((n, c, p.kernel, p.kernel), dtype="<f4")
    weights[: p.n, : p.k] = w.reshape(p.n, p.k, p.kernel, p.kernel)
    shape = dx_shape(p)
    model, graph = directory / "model.onnx", directory / "model.dxnn"
    model.write_bytes(onnx_bytes(shape, weights, np.pad(b, (0, n - p.n)), p.kernel // 2, p.relu))
    calib = directory / "range.npy"
    np.save(calib, np.linspace(-bound, bound, math.prod(shape), dtype="<f4").reshape(shape))
    run("dxcc", "cnn", model, "--calib", calib, "--calib-method", "minmax", "--check", "-o", graph)
    run("dxcc", "validate", graph)
    if "W8 weight fetches" not in run("dxcc-sim", "coverage", graph):
        raise RuntimeError("expected a W8 command stream")
    desc = run("dx_open_rt", "--inspect", graph)
    out = (1, n, *shape[2:])
    for direction, name, dims in [("input", "x", shape), ("output", "y", out)]:
        expected = f"{direction} {name} FLOAT32 shape={'x'.join(map(str, dims))} bytes={math.prod(dims) * 4}"
        if expected not in desc.splitlines():
            raise RuntimeError(f"unexpected DX-M1 I/O: {desc}")
    return graph


class Artifacts:
    def __init__(self, device, counts):
        self.device, self.counts = device, counts
        self.recent = OrderedDict()

    def bind(self, compiler, p, w, b, bound):
        root = Path(
            os.getenv("XYLO_CACHE_DIR")
            or Path(os.getenv("XDG_CACHE_HOME", Path.home() / ".cache")) / "tinygrad-xylo"
        )
        # Explicit schema version covers compiler flags, layout and calibration policy.
        key = hashlib.sha256(
            json.dumps(
                ["xylo-w8-v1", self.device, digest(tool(compiler.executable)), asdict(p), bound],
                sort_keys=True,
            ).encode()
        )
        key.update(np.ascontiguousarray(w).view("u1"))
        key.update(np.ascontiguousarray(b).view("u1"))
        target = root.resolve() / key.hexdigest()
        artifact = target / compiler.filename
        if target in self.recent and artifact.is_file() and digest(artifact) == self.recent[target]:
            self.recent.move_to_end(target)
            self.counts["memory_hits"] += 1
            return artifact
        if target.is_dir():
            if digest(artifact) != (target / "sha256").read_text():
                raise RuntimeError(f"corrupt cached artifact {target.name}")
            self.counts["disk_hits"] += 1
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
                work = Path(tmp)
                graph = compiler.emit(work, p, w, b, bound)
                ready = work / "ready"
                ready.mkdir()
                (ready / "sha256").write_text(digest(graph))
                graph.rename(ready / graph.name)
                try:
                    ready.rename(target)
                except OSError:
                    # A concurrent compiler can win publication of the same key.
                    if not artifact.is_file() or digest(artifact) != (target / "sha256").read_text():
                        raise
            self.counts["compiles"] += 1
        self.recent[target] = digest(artifact)
        if len(self.recent) > 128:
            self.recent.popitem(last=False)
        return artifact
