# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Integration tests. All numerical outputs come from a stock tinygrad realization."""

import os
import subprocess
import sys
from pathlib import Path
from importlib.metadata import version

import numpy as np
import pytest
from tinygrad import Context, Device, Tensor, Variable, dtypes, nn

from tinygrad_xylo_npu import use
from tinygrad_xylo_npu.artifacts import fits
from tinygrad_xylo_npu.backend import ARIESDevice, DXM1Device, check_device
from tinygrad_xylo_npu.match import Plan


DEVICES = [os.environ["DEVICE"]] if os.getenv("DEVICE") else ["ARIES", "DXM1"]


@pytest.fixture(params=DEVICES)
def dev(request, tmp_path, monkeypatch):
    cache = tmp_path
    # Run both sides of the A/B comparison against the same artifact directory.
    if os.getenv("XYLO_AB_DIR") and request.node.originalname not in {
        "test_cache",
        "test_corrupt_cache",
        "test_cross_process_cache",
        "test_bias_change",
    }:
        cache = Path(os.environ["XYLO_AB_DIR"])
    monkeypatch.setenv("XYLO_CACHE_DIR", str(cache / "graphs"))
    with use(request.param):
        d = Device.default
        assert version("tinygrad") == "0.14.0" and d.device == request.param
        assert d.mode == os.getenv(f"{d.device}_BACKEND_MODE", "sim")
        d.counts.clear()
        yield d


def rng(seed=1701):
    gen = np.random.default_rng(seed)

    def tensor(*shape, scale=1):
        return Tensor((gen.standard_normal(shape) * scale).astype(np.float32)).realize()

    return tensor


def linear(draw, k, n, bias=True):
    layer = nn.Linear(k, n, bias=bias)
    layer.weight = draw(n, k, scale=k**-0.5)
    if bias:
        layer.bias = draw(n, scale=0.1)
    return layer


def result(build):
    z = build(rng()).realize()
    assert z.dtype == dtypes.float32 and z.device == Device.DEFAULT
    return z.numpy()


def compare(dev, label, build, *, linear_count=0, conv_count=0, exact=False):
    with Context(DEV="CPU"):
        ref = result(build)
    got = result(build)
    assert got.shape == ref.shape and got.dtype == ref.dtype == np.float32
    assert dev.counts["linear"] >= linear_count and dev.counts["conv"] == conv_count
    assert dev.counts[dev.mode] == dev.counts["linear"] + dev.counts["conv"]
    if exact:
        assert dev.counts["fallback"] > 0 and dev.counts[dev.mode] == 0
        np.testing.assert_array_equal(got, ref)
    a, b = (v.astype(np.float64).ravel() for v in (got, ref))
    cosine = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
    print(
        f"{dev.device} {dev.mode} {label} {got.shape} cos={cosine:.8f} "
        f"linear={dev.counts['linear']} conv={dev.counts['conv']} fallback={dev.counts['fallback']}"
    )
    assert cosine >= 0.99
    if folder := os.getenv("XYLO_AB_DIR"):
        path = Path(folder) / f"{dev.device}-{label}.npy"
        if dev.mode == "sim":
            np.save(path, got)
        else:
            sim = np.load(path, allow_pickle=False)
            assert sim.shape == got.shape and sim.dtype == got.dtype
            baseline = sim.astype(np.float64).ravel()
            parity = np.dot(a, baseline) / (np.linalg.norm(a) * np.linalg.norm(baseline))
            print(f"{dev.device} device vs sim {label} cos={parity:.8f}")
            assert parity >= 0.99


@pytest.mark.parametrize("m,k,n", [(1, 64, 64), (3, 7, 11), (2, 65, 70), (5, 32, 17)])
def test_matmul(dev, m, k, n):
    compare(dev, f"matmul-{m}x{k}x{n}", lambda draw: draw(m, k).matmul(draw(k, n)), linear_count=1)


@pytest.mark.parametrize("bias", [False, True])
def test_linear(dev, bias):
    compare(dev, f"linear-bias-{bias}", lambda draw: linear(draw, 29, 37, bias)(draw(4, 29)), linear_count=1)


@pytest.mark.parametrize("kernel,pad", [(1, 0), (3, 0), (3, 1)])
def test_conv(dev, kernel, pad):
    def model(draw):
        layer = nn.Conv2d(3, 8, kernel, padding=pad)
        layer.weight = draw(8, 3, kernel, kernel, scale=0.1)
        layer.bias = draw(8, scale=0.1)
        return layer(draw(1, 3, 8, 9))

    compare(dev, f"conv-{kernel}-pad-{pad}", model, conv_count=1)


def test_mlp(dev):
    def model(draw):
        first, second = linear(draw, 23, 47), linear(draw, 47, 13)
        return second(first(draw(5, 23)).relu())

    compare(dev, "mlp", model, linear_count=2)
    assert dev.counts["relu"] == 1 and dev.counts[dev.mode] == 2


def rotate(x, cos, sin):
    a, b = x.chunk(2, dim=-1)
    return (a * cos - b * sin).cat(b * cos + a * sin, dim=-1)


def test_transformer(dev):
    def block(draw):
        x = draw(1, 5, 16)
        norm = nn.RMSNorm(16)
        h = norm(x).realize()
        q, k, v = [linear(draw, 16, 16)(h).realize() for _ in range(3)]
        angle = draw(1, 5, 8)
        co, si = angle.cos(), angle.sin()
        q, k = rotate(q, co, si), rotate(k, co, si)
        prob = ((q @ k.transpose(-1, -2)) * 0.25).softmax(axis=-1)
        attention = (prob @ v).realize()
        skip = (x + linear(draw, 16, 16)(attention).realize()).realize()
        f = linear(draw, 16, 32)(norm(skip).realize()).realize()
        return skip + linear(draw, 32, 16)(f.silu().realize()).realize()

    compare(dev, "transformer", block, linear_count=6)
    assert dev.counts["fallback"] > 0


def test_exact_fallback(dev):
    def model(draw):
        x, angle = draw(2, 9, 16), draw(2, 9, 8)
        return rotate(nn.RMSNorm(16)(x), angle.cos(), angle.sin()).silu().softmax(axis=-1)

    compare(dev, "elementwise", model, exact=True)


def test_dynamic(dev):
    def model(draw):
        rows = Variable("rows", 1, 8).bind(5)
        return (draw(8, 11)[:rows] + 1).square().sum(axis=0)

    compare(dev, "dynamic", model, exact=True)


def test_strided_fallback(dev):
    compare(dev, "strided", lambda draw: draw(1, 3, 7, 7).conv2d(draw(4, 3, 3, 3), stride=2), exact=True)


def test_cache(dev):
    draw = rng()
    w = draw(17, 31)
    x = draw(3, 17)

    def project(a, b):
        return (a @ b).numpy()

    y = project(x, w)
    assert dev.counts["compiles"] == 1
    np.testing.assert_array_equal(project(x, w), y)
    assert dev.counts["memory_hits"] == 1
    dev.artifacts.recent.clear()
    np.testing.assert_array_equal(project(x, w), y)
    assert dev.counts["disk_hits"] == 1
    y2 = project((-x).realize(), w)
    assert dev.counts["memory_hits"] == 2
    np.testing.assert_allclose(y2, -y, atol=0.3)
    assert not np.array_equal(project(x, draw(17, 31)), y)
    assert dev.counts["compiles"] == 2 and dev.counts[dev.mode] == 5
    print(dev.device, "reuse", dict(dev.counts))


def test_invalid_input(dev):
    with pytest.raises(RuntimeError, match="cannot dot"):
        Tensor.ones(3, 5).matmul(Tensor.ones(7, 4)).realize()
    assert dev.counts[dev.mode] == 0


@pytest.mark.parametrize("name,cls", [("ARIES", ARIESDevice), ("DXM1", DXM1Device)])
def test_device_errors(name, cls, tmp_path, monkeypatch):
    monkeypatch.setenv(name + "_BACKEND_MODE", "other")
    with pytest.raises(ValueError, match="sim or device"):
        cls(name)
    with pytest.raises(FileNotFoundError, match="missing NPU"):
        check_device(tmp_path / "missing")
    if not cls.allocator_type.node.exists():
        monkeypatch.setenv(name + "_BACKEND_MODE", "device")
        with pytest.raises(FileNotFoundError, match="missing NPU"):
            cls(name)


def test_memory_guard():
    assert not fits("DXM1", Plan(1, 2, 0, None, False, 1024**2, 4096, 4096, height=1024, width=1024))
    assert not fits("ARIES", Plan(1, 2, 0, None, False, 1, 15361, 1))


@pytest.mark.parametrize("dev", ["DXM1"], indirect=True)
@pytest.mark.skipif("DXM1" not in DEVICES, reason="DXM1 only")
def test_dx_chain(dev):
    from tinygrad_xylo_npu.chain import freeze_chain

    draw = rng(33)
    first, last = linear(draw, 23, 47), linear(draw, 47, 13)

    def model(x):
        return last(first(x).relu())

    x = draw(5, 23)
    eager = model(x).numpy()
    chain = freeze_chain(model, x)
    assert len(chain.graphs) == 2 and 0 < chain.device_bytes <= 7 << 29
    assert dev.counts["memory_hits"] >= 2
    np.testing.assert_array_equal(chain(x).numpy(), eager)
    if dev.mode == "sim":
        assert dev.counts["sim_chain"] == 1
    else:
        assert dev.counts["device_resident=true"] + dev.counts["device_resident=false"] == 1
    print("DXM1 chain", chain.device_bytes, "bytes", dict(dev.counts))
    with pytest.raises(ValueError, match="shape"):
        chain(draw(3, 23))
    with pytest.raises(ValueError):
        freeze_chain(lambda z: last(first(z).silu()), x)


def test_cross_process_cache(dev, tmp_path):
    script = tmp_path / "launch.py"
    script.write_text("""# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
import numpy as np
from tinygrad import Tensor, Device
from tinygrad_xylo_npu import stats
x = Tensor(np.arange(24, dtype='f').reshape(3, 8) / 24)
w = Tensor(np.eye(8, dtype='f'))
np.testing.assert_allclose((x @ w).numpy(), x.numpy(), atol=0.02)
print(Device.DEFAULT, stats().get('compiles', 0), stats().get('disk_hits', 0))
""")
    env = dict(os.environ, DEVICE=dev.device)
    for expected in ["1 0", "0 1"]:
        run = subprocess.run(
            [sys.executable, "-m", "tinygrad_xylo_npu", script],
            env=env,
            check=True,
            text=True,
            capture_output=True,
            timeout=180,
        )
        print("process", run.stdout.strip())
        assert run.stdout.strip() == f"{dev.device} {expected}"


def test_corrupt_cache(dev):
    draw = rng()
    x, w = draw(3, 7), draw(7, 11)
    (x @ w).realize()
    (graph,) = Path(os.environ["XYLO_CACHE_DIR"]).glob("*/model.*")
    graph.write_bytes(b"truncated")
    with pytest.raises(RuntimeError, match="corrupt cached artifact"):
        (x @ w).realize()
    assert dev.counts[dev.mode] == 1


def test_fused_silu_fallback(dev):
    compare(dev, "fused-silu", lambda draw: linear(draw, 23, 11)(draw(3, 23)).silu(), exact=True)


def test_nonfinite_fallback(dev):
    x = np.eye(7, dtype="f")
    x[0, 0] = np.nan
    got = (Tensor(x) @ Tensor(np.eye(7, dtype="f"))).numpy()
    with Context(DEV="CPU"):
        ref = (Tensor(x) @ Tensor(np.eye(7, dtype="f"))).numpy()
    np.testing.assert_array_equal(got, ref)
    assert dev.counts["fallback"] == 1 and dev.counts[dev.mode] == 0


def test_tinyjit_mlp(dev):
    from tinygrad import TinyJit

    def model(draw):
        first, last = linear(draw, 11, 17), linear(draw, 17, 13)

        @TinyJit
        def mlp(x):
            return last(first(x).relu())

        mlp(draw(5, 11))
        mlp(draw(5, 11))
        return mlp(draw(5, 11))

    compare(dev, "tinyjit", model, linear_count=6)
    assert dev.counts["relu"] == 3


def test_bias_change(dev):
    draw = rng(4)
    x, w, b = draw(2, 13), draw(13, 17), draw(17)
    y = (x @ w + b).numpy()
    z = (x @ w + (b + 1).realize()).numpy()
    np.testing.assert_allclose(z - y, 1, atol=1e-3)
    assert dev.counts["compiles"] == 2 and dev.counts[dev.mode] == 2
