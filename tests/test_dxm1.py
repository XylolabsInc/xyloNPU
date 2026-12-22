# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

import os
import subprocess
import unittest
from pathlib import Path

from xylo_npu import FEATURES, Runtime
from xylo_npu.plugins.dxm1 import DxM1Export

EXPORT = os.environ.get("XYLO_NPU_DEEPX_EXPORT")
REPO = "Xylolabs/Qwen3-0.6B-DEEPX"
GiB = 1 << 30


@unittest.skipUnless(
    "dx-m1" in FEATURES and EXPORT, "needs the dxm1 build and XYLO_NPU_DEEPX_EXPORT"
)
class PublishedExportTests(unittest.TestCase):
    """A published Qwen3-0.6B export: MANIFEST.json, pack metadata and decode graphs."""

    def setUp(self):
        self.root = Path(EXPORT)

    def test_runtime_plans_the_published_graphs(self):
        export = DxM1Export(self.root)
        info = export.info()
        self.assertEqual(
            (info["layers"], info["vocab"], info["head_shards"]), (28, 151936, 19)
        )
        graphs = [Path(g).name for g in export.native.graphs()]
        self.assertEqual(len(graphs), 28 * 4 + 19)
        self.assertEqual((graphs[0], graphs[-1]), ("l00_qkv.dxnn", "head18.dxnn"))
        budget = export.memory_budget(REPO)
        self.assertEqual(budget.available, 4_208_996_352)
        self.assertLess(budget.packed_weights + budget.workspace, budget.available)
        self.assertGreater(budget.packed_weights, GiB // 2)
        self.assertEqual(export.placement(), "mock")

    def test_mock_chat_uses_export_tokenizer_and_template(self):
        runtime = Runtime(mode="mock", exports={REPO: self.root})
        route = runtime.resolve(REPO)
        self.assertEqual((route.backend, route.device), ("dx-m1", "mock:0"))
        chunks = []
        reply = runtime.chat(
            REPO,
            [{"role": "user", "content": "안녕"}],
            max_new=32,
            stream=chunks.append,
        )
        self.assertEqual((reply.text, reply.finish_reason), ("mock dx-m1", "stop"))
        self.assertEqual("".join(chunks), reply.text)
        self.assertGreater(reply.prompt_tokens, 5)
        short = runtime.chat(REPO, [{"role": "user", "content": "hi"}], max_new=1)
        self.assertEqual(short.finish_reason, "length")

    def test_cli_mock_run_and_no_simulator(self):
        cli = subprocess.run(
            [
                "xylo-npu",
                "run",
                REPO,
                "Hello",
                "--mock",
                "--path",
                str(self.root),
            ],
            text=True,
            capture_output=True,
            check=True,
        )
        self.assertEqual(cli.stdout, "mock dx-m1\n")
        card = Path("/dev/dxrt0").exists()
        for mode in ("--sim",) if card else ("--sim", None):
            cli = subprocess.run(
                ["xylo-npu", "resolve", REPO, "--path", str(self.root)]
                + ([mode] if mode else []),
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertIn("no available dx-m1 device", cli.stderr)
