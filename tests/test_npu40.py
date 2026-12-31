# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

import json
import os
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from xylo_npu import FEATURES, Runtime
from xylo_npu.plugins import npu40
from xylo_npu.plugins.npu40 import default_files, pack_file

EXPORT = os.environ.get("XYLO_NPU_NPU40_EXPORT")
NPU40_RT = os.environ.get("NPU40_RT")
REPO = "Xylolabs/Qwen3.5-0.8B-NPU40"
MESSAGES = [{"role": "user", "content": "What is 2+2? Answer with one number."}]


class PackSelectionTests(unittest.TestCase):
    def test_one_top_level_pack_or_an_explicit_file(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(ValueError, "0 top-level packs"):
                pack_file(root)
            (root / "MANIFEST").write_text("")
            (root / "a.n40pack").write_bytes(b"")
            (root / "w8a8").mkdir()
            (root / "w8a8" / "b.n40pack").write_bytes(b"")
            self.assertEqual(pack_file(root), (root / "a.n40pack", root))
            self.assertEqual(
                pack_file(root / "w8a8" / "b.n40pack"),
                (root / "w8a8" / "b.n40pack", root),
            )
            (root / "c.n40pack").write_bytes(b"")
            with self.assertRaisesRegex(ValueError, "2 top-level packs"):
                pack_file(root)
            with self.assertRaises(ValueError):
                pack_file(root / "MANIFEST")

    def test_the_manifest_names_the_default_pack(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            lines = [
                f"{'0' * 64}  {n}" for n in ("x/y.n40pack", "b.n40pack", "a.n40pack")
            ]
            (root / "MANIFEST").write_text("\n".join(lines))
            self.assertEqual(default_files(root), ("b.n40pack",))
            (root / "a.n40pack").write_bytes(b"")
            self.assertEqual(pack_file(root)[0].name, "a.n40pack")
            (root / "b.n40pack").write_bytes(b"")
            self.assertEqual(pack_file(root)[0].name, "b.n40pack")
            (root / "MANIFEST").write_text(lines[0])
            with self.assertRaisesRegex(ValueError, "no top-level"):
                default_files(root)

    def test_a_card_is_offered_only_for_a_device_node(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "npu400").write_bytes(b"")
            with (
                patch.object(npu40, "DEVICES", root),
                patch.object(npu40._core, "Npu40Pack", object, create=True),
            ):
                self.assertEqual(npu40.plugin().inventory(REPO, "device", root), ())
                (root / "npu401").symlink_to("/dev/null")
                self.assertEqual(
                    npu40.plugin().inventory(REPO, "device", root),
                    (str(root / "npu401"),),
                )
                self.assertEqual(npu40.plugin().inventory(REPO, "device", None), ())


@unittest.skipUnless(
    "npu40" in FEATURES and EXPORT, "needs the npu40 build and XYLO_NPU_NPU40_EXPORT"
)
class CpuSimTests(unittest.TestCase):
    """A published Qwen3.5-0.8B global8 pack on npu40-open-runtime's CpuSim."""

    @classmethod
    def setUpClass(cls):
        cls.root = Path(EXPORT)
        cls.runtime = Runtime(mode="sim", exports={REPO: cls.root})

    def test_pack_metadata_and_budget(self):
        from xylo_npu.plugins.npu40 import Npu40Pack

        pack = Npu40Pack(self.root, "cpu-sim:0")
        info = pack.info()
        self.assertEqual(info["family"], "Qwen3_5")
        budget = pack.memory_budget(REPO)
        self.assertGreater(budget.available, 0)
        self.assertGreater(budget.packed_weights, 1 << 28)
        self.assertEqual(pack.placement(), "sim")

    def test_cpu_sim_chat_streams_real_text(self):
        route = self.runtime.resolve(REPO)
        self.assertEqual((route.backend, route.device), ("npu40", "cpu-sim:0"))
        chunks = []
        reply = self.runtime.chat(REPO, MESSAGES, max_new=8, stream=chunks.append)
        print(f"\nCpuSim reply: {reply}")
        self.assertTrue(reply.text.strip())
        self.assertEqual("".join(chunks), reply.text)
        self.assertGreater(reply.prompt_tokens, 5)
        again = self.runtime.chat(REPO, MESSAGES, max_new=8)
        self.assertEqual(again.text, reply.text)

    def test_runtime_mock_device_runs_the_same_loader(self):
        runtime = Runtime(mode="mock", exports={REPO: self.root})
        self.assertEqual(runtime.resolve(REPO).device, "mock:0")
        reply = runtime.chat(REPO, MESSAGES, max_new=4)
        self.assertEqual((reply.finish_reason, reply.completion_tokens), ("length", 4))

    @unittest.skipUnless(NPU40_RT, "needs NPU40_RT, the npu40-rt binary")
    def test_ids_equal_the_runtime_cli(self):
        prompt = MESSAGES[0]["content"]
        pack = pack_file(self.root)[0]
        cli = subprocess.run(
            [NPU40_RT, "pack-llm", pack, "--cpu-sim", "--json", "--chat"]
            + ["--prompt", prompt, "--max-tokens", "8"],
            text=True,
            capture_output=True,
            check=True,
        )
        reply = self.runtime.chat(REPO, MESSAGES, max_new=8)
        self.assertEqual(reply.token_ids, json.loads(cli.stdout)["generated_ids"])

    def test_a_kept_pack_survives_a_lost_reader(self):
        runtime = Runtime(mode="sim", exports={REPO: self.root}, keep_loaded=True)
        self.addCleanup(runtime.close)
        first = runtime.chat(REPO, MESSAGES, max_new=4)
        held = runtime._held

        def leave(text):
            raise BrokenPipeError

        with self.assertRaises(BrokenPipeError):
            runtime.chat(REPO, MESSAGES, max_new=4, stream=leave)
        self.assertEqual(runtime.chat(REPO, MESSAGES, max_new=4), first)
        self.assertIs(runtime._held[2], held[2])

    def test_template_takes_one_user_turn(self):
        with self.assertRaisesRegex(ValueError, "exactly one user message"):
            self.runtime.chat(
                REPO, [{"role": "system", "content": "x"}, *MESSAGES], max_new=2
            )

    def test_cli_sim_run(self):
        cli = subprocess.run(
            [
                "xylo-npu",
                "run",
                REPO,
                "Hi",
                "--sim",
                "--path",
                str(self.root),
                "--max-new",
                "4",
            ],
            text=True,
            capture_output=True,
            check=True,
        )
        self.assertTrue(cli.stdout.strip())
        if Path("/dev/npu400").exists():
            self.skipTest("this host has a card")
        cli = subprocess.run(
            ["xylo-npu", "resolve", REPO, "--path", str(self.root)],
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertIn("no available npu40 device", cli.stderr)
