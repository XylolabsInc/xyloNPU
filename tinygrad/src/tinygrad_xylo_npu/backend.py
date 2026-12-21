# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Stock tinygrad device ABI, synchronous CLI dispatch and Clang fallback."""

import json
import math
import os
import platform
import subprocess
import tempfile
import time
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
from tinygrad.device import Compiled, Program, TinyELF
from tinygrad.renderer.cstyle import ClangRenderer
from tinygrad.runtime.ops_cpu import CPUAllocator, CPUProgram
from tinygrad.runtime.support.compiler_cpu import ClangCompiler

from .artifacts import Artifacts, compile_aries, compile_dx, dx_shape, fits, lanes, run, tool
from .match import Plan, match


class HostAllocator(CPUAllocator):
    """CPU-compatible, synchronously accessible buffers, including offset views."""

    def floats(self, buf, count):
        if buf.size < 4 * count:
            raise ValueError("undersized projection buffer")
        return np.frombuffer(self._as_buffer(buf), dtype="<f4", count=count)


class ARIESAllocator(HostAllocator):
    node = Path("/dev/aries0")


class DXM1Allocator(HostAllocator):
    node = Path("/dev/dxrt0")


def check_device(node):
    if not node.is_char_device():
        raise FileNotFoundError(f"missing NPU character device {node}")
    if platform.system() != "Linux":
        raise RuntimeError("device mode requires Linux")
    probe = subprocess.run([tool("fuser"), node], capture_output=True, text=True, timeout=5)
    if probe.returncode != 1 or probe.stdout.strip() or probe.stderr.strip():
        raise RuntimeError(f"cannot confirm {node} is idle: {probe.stdout} {probe.stderr}")


class NPUCompiler(ClangCompiler):
    def __init__(self, target):
        super().__init__(target.arch.split(","), cachekey="xylo_v1_" + target.device)

    def compile(self, src: str) -> bytes:
        # Weights are runtime buffers. Preserve the plan alongside the exact CPU ELF.
        header, c = src.split("\n", 1)
        return header.encode() + b"\n" + super().compile(c)

    def disassemble(self, lib):
        super().disassemble(lib.split(b"\n", 1)[1])

    def bind(self, dev, plan, weights, bias, bound):
        return dev.artifacts.bind(self, plan, weights, bias, bound)


class ARIESCompiler(NPUCompiler):
    executable = "mxcc"
    filename = "model.mxqpack"
    emit = staticmethod(compile_aries)


class DXM1Compiler(NPUCompiler):
    executable = "dxcc"
    filename = "model.dxnn"
    emit = staticmethod(compile_dx)


class NPURenderer(ClangRenderer):
    has_threads = False
    supports_float4 = False

    def __init__(self, target):
        super().__init__(target)
        self.compiler = self.compiler_type(target)

    def render(self, uops):
        plan = match(uops)
        if plan and not fits(self.target.device, plan):
            plan = None
        return json.dumps(asdict(plan) if plan else None) + "\n" + super().render(uops)


class ARIESRenderer(NPURenderer):
    compiler_type = ARIESCompiler


class DXM1Renderer(NPURenderer):
    compiler_type = DXM1Compiler


class NPUProgram(Program):
    def __init__(self, dev, obj: TinyELF):
        self.dev = dev
        header, elf = obj.lib.split(b"\n", 1)
        plan = json.loads(header)
        self.plan = Plan(**plan) if plan else None
        self.cpu = CPUProgram(dev, replace(obj, lib=elf))

    def __call__(self, *bufs, global_size=(1, 1, 1), local_size=(1, 1, 1), vals=(), wait=False, timeout=None):
        p = self.plan
        if p is not None and not vals:
            arrays = {i: self.dev.allocator.floats(bufs[i], size) for i, size in p.sizes.items()}
            if all(np.isfinite(a).all() for i, a in arrays.items() if i != p.out):
                start = time.perf_counter()
                w = arrays[p.w]
                if p.height:
                    w = w.reshape(p.n, p.k, p.kernel, p.kernel)
                else:
                    w = w.reshape(p.k, p.n).T if p.transpose else w.reshape(p.n, p.k)
                b = arrays[p.bias] if p.bias is not None else np.zeros(p.n, dtype="<f4")
                result = self.execute(p, arrays[p.x], w, b)
                if result.dtype != np.float32 or result.size != p.m * p.n or not np.isfinite(result).all():
                    raise RuntimeError("invalid projection output")
                arrays[p.out][:] = result.reshape(-1)
                self.dev.counts[p.kind] += 1
                self.dev.counts[self.dev.mode] += 1
                if p.relu:
                    self.dev.counts["relu"] += 1
                return time.perf_counter() - start if wait else None
        self.dev.counts["fallback"] += 1
        return self.cpu(
            *bufs, global_size=global_size, local_size=local_size, vals=vals, wait=wait, timeout=timeout
        )


class ARIESProgram(NPUProgram):
    def execute(self, p, x, w, b):
        artifact = self.dev.compiler.bind(self.dev, p, w, b, None)
        with tempfile.TemporaryDirectory() as tmp:
            inp, out = Path(tmp) / "x.npy", Path(tmp) / "y.npy"
            np.save(inp, x.reshape((1, p.k, p.height, p.width) if p.height else (p.m, p.k)))
            node = self.dev.allocator.node
            flags = ["--cpu-sim"]
            if self.dev.mode == "device":
                check_device(node)
                flags = ["--device", node]
            info = json.loads(
                run(
                    "aries-rt",
                    "pack-onnx",
                    artifact,
                    "--inputs",
                    inp,
                    "--out-npy",
                    out,
                    "--warmup",
                    "0",
                    "--iters",
                    "1",
                    "--json",
                    *flags,
                )
            )
            if (
                info["backend"] != ("cpu-sim" if self.dev.mode == "sim" else "device")
                or info["npu_subgraphs"] != 1
            ):
                raise RuntimeError("unexpected ARIES execution plan")
            y = np.load(out, allow_pickle=False)
            expected = (
                (1, p.n, p.height + 2 * p.pad - p.kernel + 1, p.width + 2 * p.pad - p.kernel + 1)
                if p.height
                else (p.m, p.n)
            )
            if y.shape != expected:
                raise RuntimeError(f"ARIES output shape {y.shape} != {expected}")
            return y


def dx_bound(x):
    peak = float(np.max(np.abs(x)))
    return 2.0 ** math.ceil(math.log2(peak)) if peak else 1.0


class DXM1Program(NPUProgram):
    def execute(self, p, x, w, b):
        bound = dx_bound(x)
        artifact = self.dev.compiler.bind(self.dev, p, w, b, bound)
        shape = dx_shape(p)
        packed = np.zeros(shape, dtype="<f4")
        packed[0, : p.k] = (
            x.reshape(p.k, p.height, p.width) if p.height else x.reshape(p.m, p.k).T[:, None, :]
        )
        with tempfile.TemporaryDirectory() as tmp:
            inp, out = Path(tmp) / "x_0.bin", Path(tmp) / "y_0.bin"
            packed.tofile(inp)
            if self.dev.mode == "sim":
                run("dxcc-sim", "run", artifact, inp, out)
            else:
                check_device(self.dev.allocator.node)
                run("dx_open_rt", "--run", artifact, tmp, tmp, "1")
            if out.stat().st_size != lanes(p.n) * shape[2] * shape[3] * 4:
                raise RuntimeError("unexpected DX-M1 output length")
            y = np.fromfile(out, dtype="<f4").reshape(lanes(p.n), *shape[2:])[: p.n]
        if not p.height:
            return y[:, 0].T
        return y[:, 1:-1, 1:-1] if p.kernel == 3 and p.pad == 0 else y


class NPUDevice(Compiled):
    has_copy_queue = False

    def __init__(self, device):
        if ":" in device:
            raise ValueError("only device index 0 is supported")
        self.mode = os.getenv(f"{device}_BACKEND_MODE", "sim")
        if self.mode not in ("sim", "device"):
            raise ValueError(f"{device}_BACKEND_MODE must be sim or device")
        if self.mode == "device":
            check_device(self.allocator_type.node)
        self.counts = Counter()
        self.artifacts = Artifacts(device, self.counts)
        machine = platform.machine().lower()
        arch = {"aarch64": "arm64", "amd64": "x86_64"}.get(machine, machine)
        super().__init__(
            device, self.allocator_type(self), [self.renderer_type], self.program_type, arch=arch + ",native"
        )


class ARIESDevice(NPUDevice):
    allocator_type, renderer_type, program_type = ARIESAllocator, ARIESRenderer, ARIESProgram


class DXM1Device(NPUDevice):
    allocator_type, renderer_type, program_type = DXM1Allocator, DXM1Renderer, DXM1Program
