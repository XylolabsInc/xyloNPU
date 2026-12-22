# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

import hashlib
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from xylo_npu import Runtime
from xylo_npu.plugins.tensix import export_from_args, plugin

REPO = "fixture/tiny-Tenstorrent-Tensix"
DEFAULT_LOAD = {
    "dir": None,
    "max_seq": 32,
    "device_id": 0,
    "trace": False,
    "trace_mb": 0,
    "kernels": False,
}


class WorkerTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.fake = self.root / "fake"
        source = Path(__file__).with_name("fake_worker.py").read_text()
        self.fake.write_text(f"#!{sys.executable} -I\n" + source)
        self.fake.chmod(0o700)
        Tokenizer(WordLevel({"hello": 0, "world": 1, "stop": 2})).save(
            str(self.root / "tokenizer.json")
        )
        tokenizer = (self.root / "tokenizer.json").read_bytes()
        manifest = {
            "files": [
                {
                    "path": "tokenizer.json",
                    "size": len(tokenizer),
                    "sha256": hashlib.sha256(tokenizer).hexdigest(),
                }
            ]
        }
        (self.root / "manifest.json").write_text(json.dumps(manifest))
        self.env = patch.dict(
            os.environ,
            {"FAKE_LOAD": json.dumps({**DEFAULT_LOAD, "dir": str(self.root)})},
        )
        self.env.start()
        self.addCleanup(self.env.stop)
        os.environ.pop("TENSIX_KERNELS", None)
        os.environ.pop("FAKE_KERNELS", None)

    def args(self, *extra):
        base = [str(self.root), "--python", str(self.fake), "--max-seq", "32"]
        return base + ["--stop", "2", "--budget", "32", "16", "8", "4", *extra]

    def runtime(self, *extra, mode="device"):
        export, _ = export_from_args(REPO, self.args(*extra))
        return Runtime(mode=mode, plugins=[plugin(export)])

    def ask(self, runtime, text, max_new=3):
        return runtime.chat(REPO, [{"role": "user", "content": text}], max_new=max_new)

    def test_framed_worker(self):
        result = self.ask(self.runtime(), "hello")
        self.assertEqual((result.text, result.finish_reason), ("hello world", "stop"))
        self.assertEqual((result.prompt_tokens, result.completion_tokens), (2, 3))
        self.assertTrue((self.root / "exited").exists())

    def test_foreign_generation_is_cancelled(self):
        with self.assertRaisesRegex(RuntimeError, "wrong Tensix generation ID"):
            self.ask(self.runtime(), "wrong-id")
        self.assertTrue((self.root / "exited").exists())

    def test_run_options_reach_the_worker(self):
        kernels = self.root / "kernels"
        kernels.mkdir()
        load = {
            **DEFAULT_LOAD,
            "dir": str(self.root),
            "device_id": 3,
            "kernels": True,
            "passes": 2,
        }
        with patch.dict(
            os.environ, {"FAKE_LOAD": json.dumps(load), "FAKE_KERNELS": str(kernels)}
        ):
            runtime = self.runtime(
                "--device-id",
                "3",
                "--kernels",
                str(kernels),
                "--passes",
                "2",
                "--think",
            )
            self.assertEqual(runtime.resolve(REPO).device, "3")
            self.assertEqual(self.ask(runtime, "hello", 2).finish_reason, "length")
        load = {**DEFAULT_LOAD, "dir": str(self.root), "trace": True, "trace_mb": 96}
        with patch.dict(os.environ, {"FAKE_LOAD": json.dumps(load)}):
            runtime = self.runtime("--trace", "--trace-mb", "96")
            self.assertEqual(self.ask(runtime, "hello").text, "hello world")

    def test_simulator_placement_must_match_the_worker(self):
        with patch.dict(os.environ, {"FAKE_SIMULATOR": "1"}):
            self.assertEqual(
                self.ask(self.runtime("--simulator", mode="sim"), "hi").text,
                "hello world",
            )
            with self.assertRaisesRegex(RuntimeError, "requested placement"):
                self.ask(self.runtime(), "hi")
        with self.assertRaisesRegex(RuntimeError, "no available tensix"):
            self.ask(self.runtime("--simulator"), "hi")

    def test_worker_errors_are_reported(self):
        with (
            patch.dict(os.environ, {"FAKE_LOAD_ERROR": "no such export"}),
            self.assertRaisesRegex(RuntimeError, "load error: no such export"),
        ):
            self.ask(self.runtime(), "hi")
        self.assertTrue((self.root / "exited").exists())

    def test_unsupported_run_options_are_refused(self):
        for extra in (
            ["--temperature", "0.7"],
            ["--top-k", "5"],
            ["--do-sample"],
            ["--chips", "2"],
            ["--raw"],
            ["--bfp4-lofi"],
            ["--image", "a.png"],
            ["--trace", "--kernels", "/k"],
            ["--unknown"],
        ):
            with self.assertRaises(ValueError, msg=extra):
                export_from_args(REPO, self.args(*extra))
        export, max_new = export_from_args(
            REPO, self.args("--max-new", "7", "--temperature", "0")
        )
        self.assertEqual((export.context, export.trace_mb, max_new), (32, 64, 7))

    def test_bundle_aliases_reach_only_the_selected_simulator(self):
        for suffix in ("-tt-model", "-Strata-tt-model"):
            repo = "fixture/tiny" + suffix
            export, _ = export_from_args(repo, self.args("--simulator"))
            with patch.dict(os.environ, {"FAKE_SIMULATOR": "1"}):
                runtime = Runtime(mode="sim", plugins=[plugin(export)])
                self.assertEqual(runtime.resolve(repo).backend, "tensix")
                self.assertEqual(
                    runtime.chat(
                        repo, [{"role": "user", "content": "hi"}], max_new=3
                    ).text,
                    "hello world",
                )

    def test_budget_errors_stop_before_launch(self):
        for command in ("run", "resolve"):
            for available in ("27", "-1", str(2**64)):
                args = self.args("--simulator")
                args[args.index("--budget") + 1] = available
                result = subprocess.run(
                    [
                        "xylo-npu",
                        command,
                        REPO,
                        "--sim",
                        "--tensix",
                        " ".join(args),
                        "--json",
                    ],
                    capture_output=True,
                    input="",
                    text=True,
                    timeout=120,
                    check=False,
                )
                self.assertEqual(result.returncode, 2)
                self.assertEqual(result.stdout, "")
                self.assertEqual(
                    json.loads(result.stderr)["error"]["code"], "memory_budget"
                )
                self.assertFalse((self.root / "exited").exists())

    def test_cli_drives_the_worker(self):
        cli = subprocess.run(
            [
                "xylo-npu",
                "run",
                REPO,
                "hello",
                "--tensix",
                " ".join(self.args("--max-new", "2")),
            ],
            text=True,
            capture_output=True,
            check=True,
        )
        self.assertEqual(cli.stdout, "hello world\n")
