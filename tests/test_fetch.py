# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple
from unittest.mock import patch

from xylo_npu import cli, exports
from xylo_npu.api import Files
from xylo_npu.plugins import dxm1

ARIES_REPO = "org/m-Mobilint-ARIES"
DEEPX_REPO = "org/m-DEEPX"
MANIFEST_FILES = Files(("MANIFEST", "MANIFEST.json"))
SHA = "0" * 64


class FetchCall(NamedTuple):
    repo: str
    files: Files
    revision: str | None
    local_dir: Path | None


def _manifest_text(names: tuple[str, ...]) -> str:
    return "\n".join(f"{SHA}  {name}" for name in names)


class FetchTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.calls: list[FetchCall] = []

    def run_fetch(
        self,
        argv: list[str],
        *,
        manifest: tuple[str, ...] | None = None,
        snapshot_name: str = "commit0",
    ) -> tuple[str, Path]:
        self.calls = []
        snapshot = self.root / snapshot_name
        snapshot.mkdir(exist_ok=True)

        def fake_fetch(
            repo: str,
            files: Files,
            *,
            revision: str | None = None,
            local_dir: Path | None = None,
        ) -> Path:
            self.calls.append(FetchCall(repo, files, revision, local_dir))
            dest = local_dir if local_dir is not None else snapshot
            dest.mkdir(parents=True, exist_ok=True)
            if manifest is not None and "MANIFEST" in files.allow:
                (dest / "MANIFEST").write_text(_manifest_text(manifest))
            return dest

        out = io.StringIO()
        with (
            patch.object(exports, "fetch", side_effect=fake_fetch),
            redirect_stdout(out),
        ):
            cli._execute(cli._parser().parse_args(argv))
        return out.getvalue(), snapshot

    def test_aries_defaults_to_first_top_level_pack(self):
        _, snapshot = self.run_fetch(
            ["fetch", ARIES_REPO],
            manifest=("sub/first.mxqpack", "b.mxqpack", "a.mxqpack"),
            snapshot_name="rev123",
        )
        self.assertEqual(
            self.calls,
            [
                FetchCall(ARIES_REPO, MANIFEST_FILES, None, None),
                FetchCall(
                    ARIES_REPO,
                    Files(("MANIFEST", "MANIFEST.json", "b.mxqpack")),
                    snapshot.name,
                    None,
                ),
            ],
        )

    def test_revision_uses_snapshot_unless_local_dir_is_set(self):
        manifest = ("pack.mxqpack",)
        for rev in (None, "main"):
            with self.subTest(local_dir=False, revision=rev):
                argv = ["fetch", ARIES_REPO]
                if rev is not None:
                    argv += ["--revision", rev]
                self.run_fetch(argv, manifest=manifest, snapshot_name="abc1234")
                self.assertEqual([c.revision for c in self.calls], [rev, "abc1234"])
                self.assertEqual([c.local_dir for c in self.calls], [None, None])

        target = self.root / "local-export"
        for rev in (None, "v2"):
            with self.subTest(local_dir=True, revision=rev):
                argv = ["fetch", ARIES_REPO, "--local-dir", str(target)]
                if rev is not None:
                    argv += ["--revision", rev]
                self.run_fetch(argv, manifest=manifest, snapshot_name="abc1234")
                self.assertEqual([c.revision for c in self.calls], [rev, rev])
                self.assertEqual([c.local_dir for c in self.calls], [target, target])

    def test_file_replaces_default_pack_and_brings_manifest(self):
        self.run_fetch(
            [
                "fetch",
                ARIES_REPO,
                "--file",
                "w8a8/alt.mxqpack",
                "--file",
                "extra.mxqpack",
            ],
            manifest=("default.mxqpack", "w8a8/alt.mxqpack", "extra.mxqpack"),
        )
        self.assertEqual(self.calls[-1].repo, ARIES_REPO)
        self.assertEqual(
            self.calls[-1].files,
            Files(("MANIFEST", "MANIFEST.json", "w8a8/alt.mxqpack", "extra.mxqpack")),
        )
        for call in self.calls:
            self.assertNotIn("default.mxqpack", call.files.allow)

    def test_include_makes_one_call_with_given_patterns(self):
        self.run_fetch(
            [
                "fetch",
                ARIES_REPO,
                "--include",
                "MANIFEST",
                "--include",
                "w8a8/*.mxqpack",
            ],
            manifest=("default.mxqpack",),
        )
        self.assertEqual(
            self.calls,
            [FetchCall(ARIES_REPO, Files(("MANIFEST", "w8a8/*.mxqpack")), None, None)],
        )

    def test_include_with_file_raises_value_error(self):
        with self.assertRaises(ValueError):
            self.run_fetch(
                ["fetch", ARIES_REPO, "--include", "*.mxqpack", "--file", "a.mxqpack"]
            )
        self.assertEqual(self.calls, [])

    def test_deepx_fetches_plugin_files_in_one_call(self):
        self.run_fetch(["fetch", DEEPX_REPO])
        self.assertEqual(
            self.calls,
            [FetchCall(DEEPX_REPO, dxm1.FILES, None, None)],
        )
        self.assertTrue(
            {"pack/*.f16", "pack/*.f32", "prefill*/*.dxnn"}
            <= set(self.calls[0].files.allow)
        )

    def test_aries_without_top_level_pack_stops_after_manifest(self):
        for manifest in (("sub/only.mxqpack",), ("README.md",), ()):
            with self.subTest(manifest=manifest):
                with self.assertRaises(ValueError):
                    self.run_fetch(["fetch", ARIES_REPO], manifest=manifest)
                self.assertEqual(
                    self.calls,
                    [FetchCall(ARIES_REPO, MANIFEST_FILES, None, None)],
                )

    def test_prints_path_or_json_object(self):
        out, snapshot = self.run_fetch(["fetch", DEEPX_REPO])
        self.assertEqual(out, f"{snapshot}\n")

        for argv in (
            ["fetch", DEEPX_REPO, "--json"],
            ["--json", "fetch", DEEPX_REPO],
        ):
            with self.subTest(argv=argv):
                out, snapshot = self.run_fetch(argv)
                lines = out.splitlines()
                self.assertEqual(len(lines), 1)
                self.assertEqual(
                    json.loads(lines[0]),
                    {"repo": DEEPX_REPO, "path": str(snapshot)},
                )
