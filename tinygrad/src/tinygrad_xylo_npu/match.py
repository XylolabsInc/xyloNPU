# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Recognize complete FP32 reductions in tinygrad 0.14's linearized UOps."""

from dataclasses import dataclass
from itertools import permutations
from math import prod

from tinygrad import UOp, dtypes
from tinygrad.dtype import AddrSpace
from tinygrad.uop.ops import AxisType, Ops, PatternMatcher, UPat


@dataclass(frozen=True)
class Plan:
    x: int
    w: int
    out: int
    bias: int | None
    relu: bool
    m: int
    k: int
    n: int
    transpose: bool = False  # original weight storage is [K,N]
    height: int = 0
    width: int = 0
    kernel: int = 1
    pad: int = 0

    @property
    def kind(self):
        return "conv" if self.height else "linear"

    @property
    def sizes(self):
        pixels = self.height * self.width or self.m
        sizes = {self.x: pixels * self.k, self.w: self.k * self.kernel**2 * self.n, self.out: self.m * self.n}
        if self.bias is not None:
            sizes[self.bias] = self.n
        return sizes


class Unsupported(Exception):
    pass


def require(value):
    if not value:
        raise Unsupported


def literal(u):
    if u.op is Ops.CAST:
        u = u.src[0]
    require(u.op is Ops.CONST and isinstance(u.arg, (int, float)))
    return u.arg


def extent(u):
    size = literal(u.src[0])
    require(type(size) is int and size > 0)
    return size


def affine(u: UOp):
    """Coefficients by RANGE identity. None denotes a constant offset."""
    if u.op is Ops.RANGE:
        return {u: 1}
    if u.op is Ops.ADD:
        a, b = map(affine, u.src)
        return {k: a.get(k, 0) + b.get(k, 0) for k in a.keys() | b.keys()}
    if u.op in (Ops.MUL, Ops.SHL):
        scale = literal(u.src[1])
        require(type(scale) is int and 0 < scale < 2**31)
        if u.op is Ops.SHL:
            require(scale < 31)
            scale = 1 << scale
        return {k: v * scale for k, v in affine(u.src[0]).items()}
    c = literal(u)
    require(type(c) is int)
    return {None: c} if c else {}


def bounds(u):
    """Normalize each integer a < b to the affine inequality b - a > 0."""
    if u.op is Ops.AND:
        return bounds(u.src[0]) | bounds(u.src[1])
    require(u.op is Ops.CMPLT)
    a, b = map(affine, u.src)
    diff = {k: b.get(k, 0) - a.get(k, 0) for k in a.keys() | b.keys()}
    return {frozenset((k, v) for k, v in diff.items() if v)}


def access(idx):
    require(idx.op is Ops.INDEX and len(idx.src) == 2)
    param, expr = idx.src
    require(param.op is Ops.PARAM and param.addrspace == AddrSpace.GLOBAL)
    return param.arg.slot, affine(expr)


def operands(acc, left, right):
    return acc, left, right


def load(name):
    return UPat(Ops.LOAD, dtypes.float, name=name)


# A single register update must be acc += X[...] * W[...].
MAC = PatternMatcher(
    [
        (
            UPat(
                Ops.ADD,
                dtypes.float,
                src=[load("acc"), UPat(Ops.MUL, dtypes.float, src=(load("left"), load("right")))],
            ),
            operands,
        )
    ]
)


def epilogue(value, reg, end):
    relu = value.op is Ops.WHERE
    if relu:
        cond, value, zero = value.src
        require(cond.op is Ops.CMPLT and cond.src[1] is value and literal(cond.src[0]) == literal(zero) == 0)
    bias = None
    if value.op is Ops.ADD:
        first, second = value.src
        if first.op is Ops.LOAD and first.src[0].src[0].op is Ops.PARAM:
            first, second = second, first
        require(second.op is Ops.LOAD and len(second.src) == 1)
        bias = access(second.src[0])
        value = first
    require(value.op is Ops.LOAD and len(value.src) == 1)
    idx = value.src[0]
    require(idx.op is Ops.INDEX and literal(idx.src[1]) == 0)
    require(idx.src[0].op is Ops.AFTER and idx.src[0].src == (reg, end))
    return bias, relu


def identify(loops, red, x, w, out, bias, relu):
    xs, xi = access(x.src[0])
    ws, wi = access(w.src[0])
    ys, yi = access(out)
    slots = (xs, ws, ys, bias[0] if bias else None, relu)
    require(len(w.src) == 1 and len(x.src) in (1, 3))
    if len(red) == 1 and len(x.src) == 1 and len(loops) <= 2:
        r = red[0]
        k = extent(r)
        # A vector operand can eliminate either the row or column loop.
        rows = [a for a in loops if a in xi]
        cols = [a for a in loops if a in wi]
        require(len(rows) <= 1 and len(cols) <= 1 and len(rows) + len(cols) == len(loops))
        m, n = prod(map(extent, rows)), prod(map(extent, cols))
        row = {a: 1 for a in rows}
        col = {a: 1 for a in cols}
        require(bias is None or bias[1] == col)
        transposed = wi == {r: n, **col}
        require(transposed or wi == {r: 1, **{a: k for a in cols}})
        if xi == {r: 1, **{a: k for a in rows}} and yi == {**{a: n for a in rows}, **col}:
            return Plan(*slots, m, k, n, transposed)
        # A pointwise NCHW convolution collapses H,W into one spatial loop.
        if xi == {r: m, **row} and yi == {**{a: m for a in cols}, **row} and not transposed:
            return Plan(*slots, m, k, n, height=1, width=m)
    require(len(loops) == 3 and len(red) == 3)
    oc, oy, ox = loops
    ic, ky, kx = red
    n, oh, ow, k, kh, kw = map(extent, (*loops, *red))
    require(kh == kw == 3 and wi == {oc: k * 9, ic: 9, ky: 3, kx: 1})
    require(yi == {oc: oh * ow, oy: ow, ox: 1} and (bias is None or bias[1] == {oc: 1}))
    pad = int(len(x.src) == 3)
    h, width = oh + 2 - 2 * pad, ow + 2 - 2 * pad
    expected = {ic: h * width, oy: width, ox: 1, ky: width, kx: 1}
    if pad:
        expected[None] = -width - 1
        require(literal(x.src[1]) == 0)
        require(
            bounds(x.src[2])
            == {
                frozenset({(oy, 1), (ky, 1)}),
                frozenset({(ox, 1), (kx, 1)}),
                frozenset({(oy, -1), (ky, -1), (None, h + 1)}),
                frozenset({(ox, -1), (kx, -1), (None, width + 1)}),
            }
        )
    require(xi == expected)
    return Plan(*slots, oh * ow, k, n, height=h, width=width, kernel=3, pad=pad)


def match(uops: list[UOp]) -> Plan | None:
    """Reject partial, symbolic, vectorized and multi-output kernels."""
    params = [u for u in uops if u.op is Ops.PARAM]
    stores = [u for u in uops if u.op is Ops.STORE]
    if len(stores) != 3 or len(params) not in (3, 4):
        return None
    try:
        require(
            all(
                u.dtype == dtypes.float
                and u.addrspace == AddrSpace.GLOBAL
                and len(u.shape) == 1
                and type(u.shape[0]) is int
                for u in params
            )
        )
        require(not any(u.op in (Ops.IF, Ops.ENDIF) for u in uops))
        require(all(len(s.src) == 2 for s in stores))
        init, step, final = stores
        update = MAC.rewrite(step.src[1])
        require(update is not None and literal(init.src[1]) == 0)
        acc, a, b = update
        require(acc.src == (step.src[0],) and acc.src[0].op is Ops.INDEX)
        require(len(acc.src[0].src) == 2)
        after, offset = acc.src[0].src
        require(after.op is Ops.AFTER and literal(offset) == 0)
        reg = after.src[0]
        require(reg.op is Ops.BUFFER and reg.addrspace == AddrSpace.REG and reg.shape == (1,))
        loops = [u for u in uops if u.op is Ops.RANGE and u.arg[-1] is AxisType.WEAK]
        red = [u for u in uops if u.op is Ops.RANGE and u.arg[-1] is AxisType.REDUCE]
        require(sum(u.op is Ops.RANGE for u in uops) == len(loops) + len(red))
        require(len(after.src) >= 2 and after.src[1] is init and set(after.src[2:]) == set(red))
        idx = init.src[0]
        require(idx.op is Ops.INDEX and idx.src[0].op is Ops.AFTER and literal(idx.src[1]) == 0)
        require(idx.src[0].src[0] is reg and set(idx.src[0].src[1:]) == set(loops))
        ends = [u for u in uops if u.op is Ops.END]
        require(len(ends) == len(loops) + len(red))
        end = step
        for axis, close in zip(reversed(red), ends):
            require(close.src == (end, axis))
            end = close
        bias, relu = epilogue(final.src[1], reg, end)
        end = final
        for axis, close in zip(reversed(loops), ends[len(red) :]):
            require(close.src == (end, axis))
            end = close
        sizes = {p.arg.slot: p.shape[0] for p in params}
        require(set(sizes) == set(range(len(params))))
        for x, w in permutations((a, b)):
            try:
                plan = identify(loops, red, x, w, final.src[0], bias, relu)
                if plan.sizes == sizes:
                    return plan
            except Unsupported:
                continue
    except Unsupported:
        return None
    return None
