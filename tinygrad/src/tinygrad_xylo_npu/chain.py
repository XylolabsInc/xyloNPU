# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Freeze a serial tinygrad MLP for a DX-M1 session with fixed input ranges."""

import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from tinygrad import Device, Tensor, dtypes
from tinygrad.engine.realize import compile_linear, get_call_arg_uops, get_runtime
from tinygrad.uop.ops import Ops

from .artifacts import digest, lanes, run
from .backend import check_device, dx_bound


def pack(x):
    padded = np.zeros((lanes(x.shape[1]), x.shape[0]), dtype="<f4")
    padded[: x.shape[1]] = x.T
    return padded


def simulate(graph, data, directory):
    src, dst = directory / "input", directory / "output"
    data.tofile(src)
    run("dxcc-sim", "run", graph, src, dst)
    return np.fromfile(dst, dtype="<f4").reshape(-1, data.shape[1])


@dataclass(frozen=True)
class Chain:
    graphs: tuple[Path, ...]
    hashes: tuple[str, ...]
    shape: tuple[int, int]
    outputs: int
    device_bytes: int

    def __call__(self, x: Tensor):
        if x.shape != self.shape or x.dtype != dtypes.float or x.device != "DXM1":
            raise ValueError("chain requires a DXM1 FP32 input with its calibration shape")
        if tuple(map(digest, self.graphs)) != self.hashes:
            raise RuntimeError("chain artifact changed")
        dev = Device["DXM1"]
        data = pack(x.numpy())
        if not np.isfinite(data).all():
            raise ValueError("chain input must be finite")
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            if dev.mode == "sim":
                for graph in self.graphs:
                    data = simulate(graph, data, directory)
                dev.counts["sim_chain"] += 1
            else:
                src, dst = directory / "input", directory / "output"
                data.tofile(src)
                check_device(dev.allocator.node)
                status = run("xylo-dx-chain", "--run", src, dst, *self.graphs).strip()
                if status not in ("device_resident=true", "device_resident=false"):
                    raise RuntimeError("unknown DX runtime chain status")
                dev.counts[status] += 1
                data = np.fromfile(dst, dtype="<f4").reshape(-1, self.shape[0])
        if data.shape != (lanes(self.outputs), self.shape[0]) or not np.isfinite(data).all():
            raise RuntimeError("invalid chain output")
        return Tensor(data[: self.outputs].T.copy(), device="DXM1")


def freeze_chain(model, example: Tensor) -> Chain:
    """Compile a pure 2D Linear chain. Use realized parameters and a representative input."""
    if example.device != "DXM1" or example.ndim != 2 or example.dtype != dtypes.float:
        raise ValueError("expected a 2D DXM1 FP32 example")
    dev = Device["DXM1"]
    example = example.contiguous().realize()
    result = model(example).contiguous()
    calls = compile_linear(result.schedule_linear()).src
    prev, features = example.uop.base, example.shape[1]
    if len(calls) < 2:
        raise ValueError("expected at least two Linear blocks")
    stages = []
    for call in calls:
        ast = call.src[0]
        if ast.op is not Ops.PROGRAM or call.device != "DXM1":
            raise ValueError("expected only DXM1 kernels")
        p = get_runtime("DXM1", ast).plan
        args = get_call_arg_uops(call)
        if not p or p.height or p.k != features or p.m != example.shape[0] or args[p.x] is not prev:
            raise ValueError("expected consecutive static Linear blocks")
        for i in [p.w] + ([p.bias] if p.bias is not None else []):
            if (
                args[i].op is not Ops.BUFFER
                or args[i] is example.uop.base
                or not args[i].buffer.is_allocated()
            ):
                raise ValueError("expected realized constant parameters")
        prev, features = args[p.out], p.n
        stages.append((p, args))
    if result.shape != (example.shape[0], features) or result.uop.base is not prev:
        raise ValueError("expected a contiguous chain output")

    data = pack(example.numpy())
    graphs = []
    with tempfile.TemporaryDirectory() as tmp:
        for p, args in stages:
            w = args[p.w].buffer.numpy()
            w = w.reshape(p.k, p.n).T if p.transpose else w.reshape(p.n, p.k)
            b = args[p.bias].buffer.numpy() if p.bias is not None else np.zeros(p.n, dtype="<f4")
            if not all(np.isfinite(a).all() for a in (data, w, b)):
                raise ValueError("nonfinite calibration tensor")
            graph = dev.compiler.bind(dev, p, w, b, dx_bound(data))
            graphs.append(graph)
            if len(graphs) < len(stages):
                data = simulate(graph, data, Path(tmp))
    size = int(run("xylo-dx-chain", "--plan", *graphs))
    return Chain(tuple(graphs), tuple(map(digest, graphs)), example.shape, features, size)
