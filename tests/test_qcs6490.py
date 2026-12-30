# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

import base64
import copy
import hashlib
import json
import os
import shutil
import subprocess
import sys
import unittest
import wave
from contextlib import closing
from http.client import HTTPConnection
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread

from xylo_npu import Runtime
from xylo_npu.plugins.qcs6490 import (
    FIXTURE,
    SINGLE_PD_MIB,
    MockQnnRunner,
    QnnLayout,
    WorkerConfig,
    plugin,
)
from xylo_npu.server import server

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


@unittest.skipUnless(find_spec("tokenizers"), "requires the exports extra")
class QcsWorkerTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.model = self.root / "model"
        self.scripts = self.root / "runner"
        self.model.mkdir()
        self.scripts.mkdir()
        manifest = {**FIXTURE, "arch": "llama", "eos_token_id": [2, 3]}
        (self.model / "manifest.json").write_text(json.dumps(manifest))
        for name in QnnLayout.parse(manifest).artifacts() | {"embed_tokens.fp16.npy", "rope_tables.npz"}:
            (self.model / name).write_bytes(b"fixture")
        vocab = {
            text: num
            for num, text in enumerate(
                ("unknown", "template", "eos", "other_stop", "one", "two", "short")
            )
        }
        # Use the serialized format shared by the host and board tokenizers.
        (self.model / "tokenizer.json").write_text(
            json.dumps(
                {
                    "version": "1.0",
                    "pre_tokenizer": {"type": "WhitespaceSplit"},
                    "model": {
                        "type": "WordLevel",
                        "vocab": vocab,
                        "unk_token": "unknown",
                    },
                }
            )
        )
        self.write_manifest(self.model)
        self.script = self.scripts / "run_qnn_llm.py"
        shutil.copyfile(Path(__file__).with_name("fake_qnn_runner.py"), self.script)
        (self.scripts / "qnn_llm_lib.py").write_text("TEMPLATE = 1\n")

    def write_manifest(self, model):
        (model / "MANIFEST").write_text(
            "".join(
                f"{hashlib.sha256(p.read_bytes()).hexdigest()} {p.name}\n"
                for p in sorted(model.iterdir())
                if p.is_file() and p.name != "MANIFEST"
            )
        )

    def cli(self, *args, repo=REPO, model=None, runner=True, env=None):
        return subprocess.run(
            [
                "xylo-npu",
                "--json",
                "run",
                repo,
                "--path",
                str(model or self.model),
                "--qc-python",
                sys.executable,
                *(["--qc-runner", str(self.scripts)] if runner else []),
                *args,
            ],
            text=True,
            capture_output=True,
            check=False,
            timeout=30,
            env=env,
        )

    def test_cli_matches_standalone_ids_and_limit(self):
        standalone = subprocess.run(
            [
                sys.executable,
                str(self.script),
                "--model-dir",
                str(self.model),
                "--prompt=--hello",
                "--max-new-tokens=1",
            ],
            text=True,
            capture_output=True,
            check=True,
            timeout=30,
        )
        expected = json.loads(standalone.stdout.splitlines()[-1])
        cli = self.cli("--max-new", "1", "--", "--hello")
        self.assertEqual(cli.returncode, 0, cli.stderr)
        answer = json.loads(cli.stdout)
        self.assertEqual(answer["token_ids"], expected["gen_ids"])
        self.assertEqual(answer["prompt_tokens"], len(expected["prompt_ids"]))
        self.assertEqual((answer["text"], answer["placement"]), ("one", "on_device"))

    def test_cached_code_is_scoped_to_one_xylolabs_revision(self):
        repo = "Xylolabs/tiny-QC"
        cache = self.root / "hub"
        snapshots = cache / "models--Xylolabs--tiny-QC" / "snapshots"
        revision = snapshots / ("a" * 40)
        sibling = snapshots / ("b" * 40)
        shutil.copytree(self.model, revision)
        sibling.mkdir()
        (sibling / "qnn_llm_lib.py").write_text("TEMPLATE = 0\n")
        blobs = snapshots.parent / "blobs"
        blobs.mkdir()
        for source in self.scripts.iterdir():
            data = source.read_bytes()
            blob = blobs / hashlib.sha1(
                f"blob {len(data)}\0".encode() + data, usedforsecurity=False
            ).hexdigest()
            blob.write_bytes(data)
            (revision / source.name).symlink_to(blob)
        self.write_manifest(revision)
        env = {**os.environ, "HF_HUB_CACHE": str(cache)}
        allowed = self.cli("hello", repo=repo, model=revision, runner=False, env=env)
        self.assertEqual(allowed.returncode, 0, allowed.stderr)
        self.assertEqual(json.loads(allowed.stdout)["token_ids"], [4, 2])
        wrong_repo = self.cli("hello", model=revision, runner=False, env=env)
        self.assertEqual(wrong_repo.returncode, 2, wrong_repo.stderr)
        (revision / self.script.name).write_text(
            "raise AssertionError('not verified')\n"
        )
        modified = self.cli("hello", repo=repo, model=revision, runner=False, env=env)
        self.assertEqual(modified.returncode, 2, modified.stderr)
        self.assertIn("SHA-256", modified.stderr)
        self.assertEqual((revision / "events").read_text(), "load\nclose\n")

    def test_hub_blob_ids_when_there_is_no_checksum_table(self):
        repo = "Xylolabs/tiny-QC"
        cache = self.root / "hub"
        hub_repo = cache / "models--Xylolabs--tiny-QC"
        revision = hub_repo / "snapshots" / ("a" * 40)
        revision.mkdir(parents=True)
        blobs = hub_repo / "blobs"
        blobs.mkdir()
        for source in (*self.model.iterdir(), *self.scripts.iterdir()):
            if source.name == "MANIFEST":
                continue
            data = source.read_bytes()
            if source.suffix == ".py":
                digest = hashlib.sha1(
                    f"blob {len(data)}\0".encode() + data, usedforsecurity=False
                ).hexdigest()
            else:
                digest = hashlib.sha256(data).hexdigest()
            blob = blobs / digest
            blob.write_bytes(data)
            (revision / source.name).symlink_to(blob)
        env = {**os.environ, "HF_HUB_CACHE": str(cache)}
        allowed = self.cli("hello", repo=repo, model=revision, runner=False, env=env)
        self.assertEqual(allowed.returncode, 0, allowed.stderr)
        self.assertEqual(json.loads(allowed.stdout)["token_ids"], [4, 2])
        (revision / self.script.name).write_text("raise AssertionError('unverified')\n")
        refused = self.cli("hello", repo=repo, model=revision, runner=False, env=env)
        self.assertEqual(refused.returncode, 2, refused.stderr)
        self.assertIn("does not match its Hub blob ID", refused.stderr)
        self.assertEqual((revision / "events").read_text(), "load\nclose\n")

    def test_text_only_runner_supplies_stripped_stop_and_exact_ids(self):
        manifest = json.loads((self.model / "manifest.json").read_text())
        manifest["arch"] = "unlimited_ocr2_moe64"
        (self.model / "manifest.json").write_text(json.dumps(manifest))
        (self.model / "vision_special.npz").write_bytes(b"fixture")
        self.write_manifest(self.model)
        (self.scripts / "run_unlimited_ocr2_qcs6490.py").write_text(
            '''
import argparse
import json
from pathlib import Path
from tokenizers import Tokenizer

class QnnHtpUnlimitedOCR2:
    def __init__(self, directory):
        self.manifest = json.loads((directory / "manifest.json").read_text())

    def generate(self, tok, img, prompt, max_new=5):
        assert img is None
        ids = tok.encode("template " + prompt).ids
        answer = ([] if ids[-1] == 6 else [4]) + [2]
        output = [token for token in answer[:max_new] if token != 2]
        return {"text": tok.decode(output, skip_special_tokens=False),
                "generated_tokens": len(answer[:max_new])}

def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--model-dir", type=Path)
    cli.add_argument("--prompt")
    cli.add_argument("--text-only", action="store_true")
    args = cli.parse_args()
    tok = Tokenizer.from_file(str(args.model_dir / "tokenizer.json"))
    if hasattr(tok, "compile"):
        tok = tok.compile()
    model = QnnHtpUnlimitedOCR2(args.model_dir)
    model.generate(tok, None if args.text_only else object(), args.prompt)
'''
        )
        for prompt, limit, ids, reason in (
            ("hello", "2", [4], "stop"),
            ("hello", "1", [4], "length"),
            ("short", "2", [], "stop"),
        ):
            with self.subTest(prompt=prompt, limit=limit):
                result = self.cli("--max-new", limit, prompt)
                self.assertEqual(result.returncode, 0, result.stderr)
                answer = json.loads(result.stdout)
                self.assertEqual(answer["prompt_tokens"], 2)
                self.assertEqual((answer["token_ids"], answer["finish_reason"]), (ids, reason))

    def test_image_cli_python_and_http_match_runner(self):
        manifest = json.loads((self.model / "manifest.json").read_text())
        manifest.update(
            arch="paddleocr_vl", num_visual_tokens=2, image_token_id=1, past_len=8,
            vision={"ctx": "vision_ctx.onnx"},
        )
        (self.model / "manifest.json").write_text(json.dumps(manifest))
        for name in ("rope_1d.npz", "vision_ctx.onnx"):
            (self.model / name).write_bytes(b"fixture")
        self.write_manifest(self.model)
        script = self.scripts / "run_paddleocr_vl_qcs6490.py"
        shutil.copyfile(Path(__file__).with_name("fake_qnn_ocr_runner.py"), script)
        image = self.root / "page.png"
        image.write_bytes(b"page one")
        standalone = subprocess.check_output(
            [sys.executable, str(script), "--model-dir", str(self.model), "--image", str(image)],
            text=True,
        )
        expected = json.loads(standalone)
        cli = self.cli("--image", str(image))
        self.assertEqual(cli.returncode, 0, cli.stderr)
        answer = json.loads(cli.stdout)
        self.assertEqual(answer["text"], expected["text"])
        self.assertEqual(answer["prompt_tokens"], expected["prompt_tokens"])
        self.assertEqual((answer["token_ids"], answer["finish_reason"]), ([4], "stop"))
        self.assertEqual((self.model / "events").read_text(), "load\nvision\n")

        config = WorkerConfig(Path(sys.executable), self.scripts)
        runtime = Runtime(plugins=[plugin(config)], exports={REPO: self.model}, keep_loaded=True)
        self.addCleanup(runtime.close)
        too_long = [{"role": "user", "content": "one " * 8}]
        with self.assertRaisesRegex(ValueError, "exceeds context"):
            runtime.chat(REPO, too_long, image=image)
        answer = runtime.chat(REPO, [{"role": "user", "content": "OCR:"}], image=image)
        self.assertEqual(answer.text, expected["text"])
        self.assertEqual((self.model / "events").read_text(), "load\nvision\nvision\n")
        runtime.close()

        with server(runtime, [REPO], port=0) as httpd:
            thread = Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.02})
            thread.start()
            conn = HTTPConnection(*httpd.server_address, timeout=20)
            try:
                for pixels, stream, output in (
                    (b"page one", False, expected["text"]),
                    (b"page two", True, "<doc>two</doc>"),
                ):
                    data = base64.b64encode(pixels).decode()
                    parts = [
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{data}"}},
                        {"type": "text", "text": "OCR:"},
                    ]
                    conn.request(
                        "POST", "/v1/chat/completions",
                        json.dumps({"model": REPO, "messages": [{"role": "user", "content": parts}], "stream": stream}),
                    )
                    response = conn.getresponse()
                    body = response.read().decode()
                    self.assertEqual(response.status, 200, body)
                    if stream:
                        self.assertIn(json.dumps({"content": output}), body)
                        self.assertTrue(body.endswith("data: [DONE]\n\n"))
                    else:
                        self.assertEqual(json.loads(body)["choices"][0]["message"]["content"], output)
                self.assertEqual((self.model / "events").read_text(), "load\nvision\nvision\n")
            finally:
                conn.close()
                httpd.shutdown()
                thread.join()

    def test_runner_failure_reports_stage_and_rolls_back(self):
        source = self.script.read_text()
        self.script.write_text(
            source.replace('assert ids[0] == TEMPLATE', 'raise RuntimeError("worker failure")')
        )
        result = self.cli("hello")
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("QCS6490 generate: RuntimeError: worker failure", result.stderr)
        self.assertEqual((self.model / "events").read_text(), "load\nclose\n")

    def test_audio_cli_python_and_http_match_runner(self):
        manifest = json.loads((self.model / "manifest.json").read_text())
        for name in ("rot_q.fp16.npy", "mel_filters.npy", "embed_positions.fp16.npy"):
            (self.model / name).write_bytes(b"fixture")
        waves = []
        for value, frames in ((1, 3), (0, 4)):
            path = self.root / f"speech-{value}.wav"
            with wave.open(str(path), "wb") as wav:
                wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                wav.writeframes(bytes((value, 0)) * frames)
            waves.append(path)
        user = [{"role": "user", "content": ""}]
        for arch, script_name, fields, token_counts in (
            ("qwen3_asr", "run_qwen3_asr_qc.py", {"ctx_len": 32}, [5, 6]),
            ("whisper", "run_whisper_qc.py", {
                "max_target_positions": 32, "sot_id": 1, "lang_ids": {"en": 6},
                "transcribe_id": 1, "notimestamps_id": 1, "eos_id": 2,
            }, [4, 4]),
        ):
            with self.subTest(arch=arch):
                model = {key: value for key, value in manifest.items() if key != "ctx_len"}
                model.update(arch=arch, past_len=31, **fields)
                (self.model / "manifest.json").write_text(json.dumps(model))
                self.write_manifest(self.model)
                script = self.scripts / script_name
                shutil.copyfile(Path(__file__).with_name("fake_qnn_asr_runner.py"), script)
                standalone = subprocess.check_output(
                    [sys.executable, str(script), "--model-dir", str(self.model), "--wav", str(waves[0])],
                    text=True,
                )
                expected = json.loads(standalone)
                (self.model / "events").unlink()
                cli = self.cli("--audio", str(waves[0]))
                self.assertEqual(cli.returncode, 0, cli.stderr)
                answer = json.loads(cli.stdout)
                self.assertEqual(answer["text"], expected["text"])
                self.assertEqual(answer["prompt_tokens"], token_counts[0])
                self.assertEqual(answer["completion_tokens"], expected["gen_tokens"])
                self.assertEqual((answer["token_ids"], answer["finish_reason"]), ([4, 5], "stop"))
                self.assertEqual((self.model / "events").read_text(), "load\naudio\n")
                (self.model / "events").unlink()

                config = WorkerConfig(Path(sys.executable), self.scripts)
                with closing(Runtime(plugins=[plugin(config)], exports={REPO: self.model}, keep_loaded=True)) as runtime:
                    answer = runtime.chat(REPO, user, audio=waves[0].read_bytes(), max_new=1)
                    self.assertEqual((answer.text, answer.token_ids, answer.finish_reason), (
                        "Transcript: one", [4], "length",
                    ))
                    with self.assertRaisesRegex(ValueError, "needs audio"):
                        runtime.chat(REPO, user)
                    with self.assertRaisesRegex(ValueError, "audio-only"):
                        runtime.chat(REPO, [{"role": "user", "content": "hi"}], audio=waves[0])

                    with server(runtime, [REPO], port=0) as httpd:
                        thread = Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.02})
                        thread.start()
                        conn = HTTPConnection(*httpd.server_address, timeout=20)
                        try:
                            for path, count, output in zip(waves, token_counts, (expected["text"], "Transcript: two one"), strict=True):
                                data = base64.b64encode(path.read_bytes()).decode()
                                parts = [{"type": "input_audio", "input_audio": {"format": "wav", "data": data}}]
                                conn.request("POST", "/v1/chat/completions", json.dumps({
                                    "model": REPO, "messages": [{"role": "user", "content": parts}],
                                }))
                                response = conn.getresponse()
                                body = json.loads(response.read())
                                self.assertEqual(response.status, 200, body)
                                self.assertEqual(body["choices"][0]["message"]["content"], output)
                                self.assertEqual(body["usage"]["prompt_tokens"], count)
                        finally:
                            conn.close()
                            httpd.shutdown()
                            thread.join()
                    events = "load\naudio\n" * 3 if arch == "qwen3_asr" else "load\naudio\naudio\naudio\n"
                    self.assertEqual((self.model / "events").read_text(), events)
                (self.model / "events").unlink()

    def test_qwen_drive_only_requires_the_text_graphs(self):
        manifest = json.loads((self.model / "manifest.json").read_text())
        manifest.update(
            arch="qwen_drive",
            lm_head_splits=[{"ctx": manifest.pop("lm_head_ctx")}],
            vision={"ctx": "vision_ctx.onnx"},
            planner={"ctx": "planner_ctx.onnx"},
        )
        (self.model / "manifest.json").write_text(json.dumps(manifest))
        self.write_manifest(self.model)
        (self.model / ".eval_planner.npz").write_text("unused")
        source = (
            self.script.read_text()
            .replace("QnnHtpLLM", "QnnHtpQwen35")
            .replace("max_new_tokens", "max_new")
            .replace("--max-new-tokens", "--max-new")
            .replace("gen_ids", "generated_ids")
        )
        (self.scripts / "run_qwen3_5_qcs6490.py").write_text(source)
        result = self.cli("--max-new", "1", "hello")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["token_ids"], [4])

    def test_serve_keeps_model_and_formats_each_prompt(self):
        with subprocess.Popen(
            [
                "xylo-npu",
                "--json",
                "serve",
                "--port",
                "0",
                "--model",
                REPO,
                "--path",
                f"{REPO}={self.model}",
                "--qc-python",
                sys.executable,
                "--qc-runner",
                str(self.scripts),
            ],
            text=True,
            stdout=subprocess.PIPE,
        ) as process:
            try:
                from urllib.parse import urlparse

                url = urlparse(json.loads(process.stdout.readline())["url"])
                for prompt, answer, stream in (
                    ("hello", "one", False),
                    ("short", "two", True),
                ):
                    conn = HTTPConnection(url.hostname, url.port, timeout=20)
                    try:
                        conn.request(
                            "POST",
                            "/v1/chat/completions",
                            json.dumps(
                                {
                                    "model": REPO,
                                    "messages": [
                                        {"role": "system", "content": "default"},
                                        {"role": "user", "content": prompt},
                                    ],
                                    "stream": stream,
                                }
                            ),
                        )
                        response = conn.getresponse()
                        body = response.read().decode()
                        self.assertEqual(response.status, 200, body)
                        if stream:
                            self.assertIn('"content": "two"', body)
                            self.assertIn('"finish_reason": "length"', body)
                            self.assertTrue(body.endswith("data: [DONE]\n\n"))
                        else:
                            choice = json.loads(body)["choices"][0]
                            self.assertEqual(choice["message"]["content"], answer)
                            self.assertEqual(choice["finish_reason"], "stop")
                    finally:
                        conn.close()
                self.assertEqual((self.model / "events").read_text(), "load\n")
            finally:
                process.terminate()
                process.wait(timeout=20)
        self.assertEqual((self.model / "events").read_text(), "load\nclose\n")

    def test_resolve_requires_contexts_and_does_not_start_runner(self):
        config = WorkerConfig(Path(sys.executable), self.scripts)
        runtime = Runtime(plugins=[plugin(config)], exports={REPO: self.model})
        self.assertEqual(runtime.resolve(REPO).device, "0")
        self.assertFalse((self.model / "events").exists())
        (self.model / FIXTURE["lm_head_ctx"]).unlink()
        with self.assertRaises(FileNotFoundError):
            runtime.resolve(REPO)
