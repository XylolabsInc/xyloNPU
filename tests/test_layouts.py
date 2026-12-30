# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

"""Tiny local copies of the public export layouts. No weight or worker downloads."""

import hashlib
import json
import struct
import unittest
import zlib
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from xylo_npu import Runtime, exports
from xylo_npu.plugins.qcs6490 import FIXTURE, QnnLayout


def pack_header(version):
    first = struct.pack("<4sH42xQ4x", b"MXQP", version, 64)
    return first + struct.pack("<I", zlib.crc32(first))


def graph_data(header=b'{"version":9}'):
    return (
        struct.pack("<4sIQI12x", b"DXNN", 9, len(header), zlib.crc32(header)) + header
    )


class LayoutTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.entries = []

    def put(self, name, content=b"data"):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        data = json.dumps(content).encode() if isinstance(content, dict) else content
        path.write_bytes(data)
        self.entries.append(
            {
                "path": name,
                "sha256": hashlib.sha256(data).hexdigest(),
                "size": len(data),
            }
        )
        return path

    def seal(self, repo=None):
        if repo:
            manifest = {"repo": repo, "files": self.entries}
            (self.root / "MANIFEST.json").write_text(json.dumps(manifest))
        else:
            (self.root / "MANIFEST").write_text(
                "".join(
                    f"{f['sha256']}  {f['size']}  {f['path']}\n" for f in self.entries
                )
            )

    def inspect(self, repo, path=None):
        with patch("subprocess.Popen", side_effect=AssertionError("unexpected worker")):
            result = Runtime(exports={repo: path or self.root}).inspect(repo)
        self.assertIsNone(result["device"])
        return result["artifact"]

    def test_mxqp_default_and_explicit_variant(self):
        repo = "Xylolabs/gemma-4-E2B-it-Mobilint-ARIES"
        self.put("default.mxqpack", pack_header(1))
        pack = self.put("w4a8/quant.mxqpack", pack_header(2))
        self.seal()
        self.assertEqual(self.inspect(repo)["version"], 1)
        self.assertEqual(self.inspect(repo, pack)["version"], 2)
        pack.write_bytes(pack_header(1))
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            self.inspect(repo, pack)
        self.put("bad.mxqpack", pack_header(3))
        self.seal()
        with self.assertRaisesRegex(ValueError, "v1 or v2"):
            self.inspect(repo, self.root / "bad.mxqpack")

    def test_dx_open_llm_shards_and_selected_graph(self):
        repo = "Xylolabs/Qwen3-0.6B-DEEPX"
        self.put(
            "pack/dims.txt",
            b"28 1024 3072 16 8 128 151936 8192 256 1 1e-06 2 151645 151643",
        )
        self.put("pack/tokenizer.json", {})
        self.put("pack/tokenizer_config.json", {})
        self.put("pack/chat_template.jinja")
        graph = self.put("graphs/l00_qkv.dxnn", graph_data())
        for i in range(19):
            self.put(f"graphs/head{i:02}.dxnn", graph_data())
        self.seal(repo)
        self.assertEqual(self.inspect(repo), {"format": "dx_open_llm", "graphs": 20})
        self.assertEqual(self.inspect(repo, graph)["format"], "dxnn")
        with self.assertRaisesRegex(ValueError, "expected"):
            self.inspect("Xylolabs/other-DEEPX")
        (self.root / "graphs/head14.dxnn").unlink()
        with self.assertRaisesRegex(FileNotFoundError, "head14"):
            self.inspect(repo)
        with self.assertRaisesRegex(FileNotFoundError, "head14"):
            Runtime(mode="mock", exports={repo: self.root}).chat(
                repo, [{"role": "user", "content": "hi"}]
            )

    def test_standalone_graph_manifest_and_corrupt_preamble(self):
        repo = "org/driving-DEEPX"
        for contents in (graph_data(), graph_data()[:-1], b"wrong"):
            path = self.put("driving/variant/model.dxnn", contents)
            info = {
                "repo_id": repo,
                "artifacts": [
                    {
                        "filename": "driving/variant/model.dxnn",
                        "bytes": len(contents),
                        "sha256": hashlib.sha256(contents).hexdigest(),
                    }
                ],
            }
            (self.root / "MANIFEST.json").write_text(json.dumps(info))
            if contents == graph_data():
                self.assertEqual(self.inspect(repo, path)["graphs"], 1)
            else:
                with self.assertRaisesRegex(ValueError, "DXNN"):
                    self.inspect(repo, path)

    def test_dxnn_header_can_exceed_the_metadata_limit(self):
        repo = "org/large-header-DEEPX"
        header = b'{"version":9}'.ljust(5 << 20)
        self.put("model.dxnn", graph_data(header))
        self.seal(repo)
        self.assertEqual(self.inspect(repo), {"format": "dxnn", "graphs": 1})

    def test_tensix_bundle_reconciles_both_pins_without_running_code(self):
        for stem, engine, chips in [
            ("gpt-oss-20b", "tensix-runner", 1),
            ("hydra-1-flash-Strata", "tt-strata", 4),
        ]:
            self.entries.clear()
            repo = f"Xylolabs/{stem}-tt-model"
            weights = "org/model"
            revision = "e" * 40
            self.put(
                "bundle_config.json",
                {
                    "bundle_repo": repo,
                    "engine": engine,
                    "weights_repo": weights,
                    "weights_revision": revision,
                    "chips": chips,
                },
            )
            self.put(
                "tt_kernel_manifest.json",
                {
                    "device_count": chips,
                    "weights": {"repo_id": weights, "revision": revision},
                },
            )
            self.seal()
            result = self.inspect(repo)
            self.assertEqual((result["engine"], result["chips"]), (engine, chips))
            self.entries.pop()
            self.put(
                "tt_kernel_manifest.json",
                {
                    "device_count": chips,
                    "weights": {"repo_id": weights, "revision": "d" * 40},
                },
            )
            self.seal()
            with self.assertRaisesRegex(ValueError, "inconsistent"):
                self.inspect(repo)

    def test_packed_variant_and_weight_index(self):
        repo = "Xylolabs/Qwen3-8B-Tenstorrent-Tensix"
        variant = self.root / "bfp4-packed"
        self.put(
            "bfp4-packed/tensix_pack.json",
            {
                "format": "tensix-bfp-tiles",
                "format_version": 1,
                "tensors": {"w": {"format": "bfp4"}},
            },
        )
        self.put("bfp4-packed/tokenizer.json", {})
        self.put("bfp4-packed/config.json", {})
        self.put(
            "bfp4-packed/model.safetensors.index.json",
            {"weight_map": {"w": "first.safetensors", "b": "last.safetensors"}},
        )
        self.put("bfp4-packed/first.safetensors")
        part = self.put("bfp4-packed/last.safetensors")
        self.seal()
        with self.assertRaisesRegex(ValueError, "bfp4-packed"):
            self.inspect(repo)
        self.assertEqual(self.inspect(repo, variant)["shards"], 2)
        part.unlink()
        with self.assertRaisesRegex(FileNotFoundError, "last.safetensors"):
            self.inspect(repo, variant)

    def test_qnn_split_head_multi_pd_and_shared_binary(self):
        repo = "Xylolabs/Qwen3-8B-QC"
        shard = {
            k: v for k, v in FIXTURE["shards"][0].items() if not k.startswith("bin_")
        }
        shard["bin_shared"] = "shared.bin"
        parts = [{"ctx": f"head{i}.onnx", "bin": f"head{i}.bin"} for i in range(2)]
        data = {
            **FIXTURE,
            "shards": [shard],
            "shared_context": True,
            "lm_head_parts": parts,
        }
        self.put("manifest.json", data)
        for name in QnnLayout.parse(data).artifacts():
            self.put(name)
        self.put("qnn_multipd.py", b"raise AssertionError('must not execute')")
        self.seal()
        info = self.inspect(repo)
        self.assertTrue(info["qnn_multipd"])
        self.assertTrue(info["contexts_verified"])
        self.assertEqual(info["heads"], 2)
        (self.root / "head1.bin").unlink()
        with self.assertRaisesRegex(FileNotFoundError, "head1.bin"):
            self.inspect(repo)
        with self.assertRaisesRegex(FileNotFoundError, "head1.bin"):
            Runtime(mode="mock", exports={repo: self.root}).resolve(repo)

    def test_qnn_corrupt_fields_fail_without_type_coercion(self):
        for bad in [
            {"past_len": "1023"},
            {"num_loops": False},
            {"htp_arch": 68.0},
            {"num_key_value_heads": 0},
            {"total_ar1_bin_mb": float("nan")},
            {"lm_head_parts": [None]},
            {"lm_head_ctx": "../escape.onnx"},
            {"eos_token_id": 2**32},
            {"shards": [{}]},
            {"shards": ["x"]},
        ]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                QnnLayout.parse({**FIXTURE, **bad})

    def test_bad_manifest_entries_are_rejected_before_file_access(self):
        self.put("a.bin")
        valid = self.entries[0]
        for bad in [
            {"path": p}
            for p in ("../a.bin", "/tmp/a.bin", "a//b", "./a.bin", "C:\\a.bin")
        ] + [{"sha256": "abc"}, {"size": -1}, {"size": True}, {"size": "4"}, {}]:
            self.entries = [valid, {**valid, **bad}]
            self.seal("org/test-DEEPX")
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                exports.digests(self.root)

    def test_hub_snapshot_links_keep_the_selected_filename(self):
        repo = "org/tiny-Mobilint-ARIES"
        model = self.root / "models--org--tiny-Mobilint-ARIES"
        snapshot = model / "snapshots" / ("b" * 40)
        snapshot.mkdir(parents=True)
        blob = model / "blobs" / ("a" * 64)
        blob.parent.mkdir()
        blob.write_bytes(pack_header(1))
        local = snapshot / "tiny.mxqpack"
        local.symlink_to(blob)
        (snapshot / "MANIFEST").write_text(
            f"{hashlib.sha256(blob.read_bytes()).hexdigest()}  tiny.mxqpack\n"
        )
        self.assertEqual(self.inspect(repo, local)["file"], "tiny.mxqpack")
        local.unlink()
        local.symlink_to(self.put("foreign"))
        with self.assertRaisesRegex(ValueError, "outside"):
            self.inspect(repo, local)
