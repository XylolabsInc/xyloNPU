# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

import pytest


@pytest.mark.parametrize(
    "segmented, width", [(False, 32), (True, 8), (True, 16), (True, 24), (True, 32)]
)
def test_stale_cache_probe_uses_a_slot_outside_the_write(segmented, width):
    ct = pytest.importorskip("coremltools")
    import numpy as np
    from build_ane_fixture import BLOCK, CACHE_BLOCK, WIDTH, cache_states, layer_body
    from coremltools.converters.mil import Builder as mb
    from coremltools.converters.mil.mil import Function, types

    for rows in (1, BLOCK):
        start = width - CACHE_BLOCK if segmented else 0
        for pos in range(start, width, rows):
            states = cache_states(width, segmented)
            inputs = {
                "ids": mb.placeholder((1, rows), dtype=types.int32),
                "mask": mb.placeholder((1, 1, rows, width), dtype=types.fp16),
                **states,
            }
            with Function(inputs, opset_version=ct.target.macOS15) as fn:
                layer_body(
                    fn.inputs["ids"],
                    mb.const(val=np.array([pos], dtype=np.int32)),
                    fn.inputs["mask"],
                    [fn.inputs[state] for state in states],
                    np.zeros((WIDTH - 1, WIDTH), dtype=np.float16),
                    0,
                    rows,
                    width,
                    segmented,
                )
            (probe,) = (op for op in fn.operations if op.op_type == "gather")
            slot = probe.indices.val.item()
            assert 0 <= slot < probe.x.shape[0], (width, rows, pos, slot)
            assert not pos <= slot < pos + rows, (width, rows, pos, slot)
            if pos % CACHE_BLOCK == 0:
                assert slot == pos + rows
