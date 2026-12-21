# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

import copy
import os
import subprocess
import unittest
from pathlib import Path

from xylo_npu import Runtime
from xylo_npu.plugins.qcs6490 import SINGLE_PD_MIB, MockQnnRunner, QnnLayout

REPO = "fixture/tiny-QC"
# The layout fields of a published Llama-3.2-1B-Instruct-QC manifest, without KV scales.
LLAMA = {
    "model": "meta-llama/Llama-3.2-1B-Instruct",
    "arch": "llama",
    "htp_arch": 68,
    "ctx_len": 1024,
    "past_len": 1023,
    "ar_prefill": 64,
    "num_layers": 16,
    "num_loops": 1,
    "num_key_value_heads": 8,
    "head_dim": 64,
    "eos_token_id": [128001, 128008, 128009],
    "dual_rope": False,
    "kv_dtype": "uint8",
    "shards": [
        {
            "layer_start": start,
            "num_layers": 8,
            "ctx_ar1": f"shard{i}_ar1_w4a16_htpv68_ctx.onnx",
            "bin_ar1": f"shard{i}_ar1_w4a16_htpv68_ctx_qnn.bin",
            "ctx_ar64": f"shard{i}_ar64_w4a16_htpv68_ctx.onnx",
            "bin_ar64": f"shard{i}_ar64_w4a16_htpv68_ctx_qnn.bin",
        }
        for i, start in enumerate((0, 8))
    ],
    "lm_head_ctx": "lm_head_w8a16_htpv68_ctx.onnx",
    "total_ar1_bin_mb": 764.06,
    "total_ar64_bin_mb": 504.83,
}


class QcsTests(unittest.TestCase):
    def test_fixture_runs_through_cli_and_server_path(self):
        runtime = Runtime(mode="mock")
        self.assertEqual(
            runtime.chat(REPO, [{"role": "user", "content": "hi"}]).text, "mock qcs6490"
        )
        cli = subprocess.run(
            ["xylo-npu", "run", REPO, "hi", "--mock", "--max-new", "4"],
            text=True,
            capture_output=True,
            check=True,
        )
        self.assertEqual(cli.stdout, "mock\n")

    def test_layout_matches_the_runner(self):
        layout = QnnLayout.parse(LLAMA)
        self.assertEqual((layout.ctx, layout.past_len, layout.layers), (1024, 1023, 16))
        self.assertEqual(len(layout.shards), 2)
        budget = layout.budget()
        self.assertEqual(budget.kv_cache, 16 * 2 * 8 * 1023 * 64)
        self.assertLess(budget.packed_weights + budget.kv_cache, budget.available)
        runner = MockQnnRunner(layout, [5, 6, 128009])
        out = runner.generate(list(range(130)), 8, set(layout.eos))
        self.assertEqual(out["gen_ids"], [5, 6, 128009])
        self.assertEqual(out["prefill_chunks"], 3)
        self.assertEqual(runner.calls, {"ar_prefill": 6, "ar1": 4, "head": 3})
        # The runner stops at the context end even without a stop ID.
        out = MockQnnRunner(layout, [5]).generate(list(range(1022)), 8, set())
        self.assertEqual(len(out["gen_ids"]), 3)

    def test_invalid_manifests_are_refused(self):
        def broken(change):
            m = copy.deepcopy(LLAMA)
            change(m)
            return m

        for change in (
            lambda m: m.update(htp_arch=73),
            lambda m: m.update(ctx_len=1000),
            lambda m: m.update(kv_dtype="fp16"),
            lambda m: m["shards"][1].update(layer_start=9),
            lambda m: m["shards"][0].pop("ctx_ar64"),
            lambda m: m.pop("lm_head_ctx"),
            lambda m: m.update(eos_token_id="x"),
        ):
            with self.assertRaises((ValueError, KeyError)):
                QnnLayout.parse(broken(change))
        oversized = QnnLayout.parse(
            broken(lambda m: m.update(total_ar1_bin_mb=SINGLE_PD_MIB + 1))
        )
        budget = oversized.budget()
        self.assertGreater(budget.packed_weights, budget.available)

    @unittest.skipUnless(
        os.environ.get("XYLO_NPU_QC_EXPORT"), "XYLO_NPU_QC_EXPORT is unset"
    )
    def test_published_export_metadata(self):
        local = Path(os.environ["XYLO_NPU_QC_EXPORT"])
        repo = "Xylolabs/Llama-3.2-1B-Instruct-QC"
        runtime = Runtime(mode="mock", exports={repo: local})
        self.assertEqual(runtime.resolve(repo).device, "mock:0")
        reply = runtime.chat(repo, [{"role": "user", "content": "Hello"}], max_new=16)
        self.assertEqual((reply.text, reply.finish_reason), ("mock qcs6490", "stop"))
        self.assertGreater(reply.prompt_tokens, 5)
        with self.assertRaisesRegex(RuntimeError, "no available qcs6490"):
            Runtime(mode="device", exports={repo: local}).resolve(repo)
