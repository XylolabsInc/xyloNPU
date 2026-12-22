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
from xylo_npu.plugins import aries
from xylo_npu.plugins.aries import default_files, pack_file

EXPORT = os.environ.get("XYLO_NPU_ARIES_EXPORT")
ARIES_RT = os.environ.get("ARIES_RT")
REPO = "Xylolabs/Qwen3.5-0.8B-Mobilint-ARIES"
MESSAGES = [{"role": "user", "content": "What is 2+2? Answer with one number."}]


class PackSelectionTests(unittest.TestCase):
    def test_one_top_level_pack_or_an_explicit_file(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(ValueError, "0 top-level packs"):
                pack_file(root)
            (root / "MANIFEST").write_text("")
            (root / "a.mxqpack").write_bytes(b"")
            (root / "w8a8").mkdir()
            (root / "w8a8" / "b.mxqpack").write_bytes(b"")
            self.assertEqual(pack_file(root), (root / "a.mxqpack", root))
            self.assertEqual(
                pack_file(root / "w8a8" / "b.mxqpack"),
                (root / "w8a8" / "b.mxqpack", root),
            )
            (root / "c.mxqpack").write_bytes(b"")
            with self.assertRaisesRegex(ValueError, "2 top-level packs"):
                pack_file(root)
            with self.assertRaises(ValueError):
                pack_file(root / "MANIFEST")

    def test_the_manifest_names_the_default_pack(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            lines = [
                f"{'0' * 64}  {n}" for n in ("x/y.mxqpack", "b.mxqpack", "a.mxqpack")
            ]
            (root / "MANIFEST").write_text("\n".join(lines))
            self.assertEqual(default_files(root), ("b.mxqpack",))
            (root / "a.mxqpack").write_bytes(b"")
            self.assertEqual(pack_file(root)[0].name, "a.mxqpack")
            (root / "b.mxqpack").write_bytes(b"")
            self.assertEqual(pack_file(root)[0].name, "b.mxqpack")
            (root / "MANIFEST").write_text(lines[0])
            with self.assertRaisesRegex(ValueError, "no top-level"):
                default_files(root)

    def test_a_card_is_offered_only_for_a_device_node(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "aries0").write_bytes(b"")
            with (
                patch.object(aries, "DEVICES", root),
                patch.object(aries._core, "AriesPack", object, create=True),
            ):
                self.assertEqual(aries.plugin().inventory(REPO, "device", root), ())
                (root / "aries1").symlink_to("/dev/null")
                self.assertEqual(
                    aries.plugin().inventory(REPO, "device", root),
                    (str(root / "aries1"),),
                )
                self.assertEqual(aries.plugin().inventory(REPO, "device", None), ())


@unittest.skipUnless(
    "aries" in FEATURES and EXPORT, "needs the aries build and XYLO_NPU_ARIES_EXPORT"
)
class CpuSimTests(unittest.TestCase):
    """A published Qwen3.5-0.8B global8 pack on aries-open-runtime's CpuSim."""

    @classmethod
    def setUpClass(cls):
        cls.root = Path(EXPORT)
        cls.runtime = Runtime(mode="sim", exports={REPO: cls.root})

    def test_pack_metadata_and_budget(self):
        from xylo_npu.plugins.aries import AriesPack

        pack = AriesPack(self.root, "cpu-sim:0")
        info = pack.info()
        self.assertEqual(info["family"], "Qwen3_5")
        budget = pack.memory_budget(REPO)
        self.assertEqual(budget.available, 4 << 32)
        self.assertGreater(budget.packed_weights, 1 << 28)
        self.assertEqual(pack.placement(), "sim")

    def test_cpu_sim_chat_streams_real_text(self):
        route = self.runtime.resolve(REPO)
        self.assertEqual((route.backend, route.device), ("aries", "cpu-sim:0"))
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

    @unittest.skipUnless(ARIES_RT, "needs ARIES_RT, the aries-rt binary")
    def test_ids_equal_the_runtime_cli(self):
        prompt = MESSAGES[0]["content"]
        pack = pack_file(self.root)[0]
        cli = subprocess.run(
            [ARIES_RT, "pack-llm", pack, "--cpu-sim", "--json", "--chat"]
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
        if Path("/dev/aries0").exists():
            self.skipTest("this host has a card")
        cli = subprocess.run(
            ["xylo-npu", "resolve", REPO, "--path", str(self.root)],
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertIn("no available aries device", cli.stderr)
