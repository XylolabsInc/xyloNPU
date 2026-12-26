# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

import hashlib
import json
import os
import socket
import struct
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from http.client import HTTPConnection, HTTPResponse
from pathlib import Path
from threading import Barrier, Event, Thread
from time import sleep

import pytest
from xylo_npu import FEATURES, Runtime, _core
from xylo_npu.cli import diagnostic, main
from xylo_npu.plugins import ane
from xylo_npu.server import server

REPO = "fixture/tiny-CoreML"
MESSAGES = [{"role": "user", "content": "a b c d e f g h i"}]
NATIVE_IDS = [13, 2, 14, 13, 14, 2]
HEAD_IDS = [3, 17, 2, 7, 5, 10]
PACKAGE = "blocks/part.mlpackage"
WEIGHTS = "Data/weights/weights.bin"


def write_json(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


@pytest.fixture
def layout_files(tmp_path):
    root = tmp_path / "export"
    package = root / PACKAGE
    (package / WEIGHTS).parent.mkdir(parents=True)
    write_json(
        package / "Manifest.json",
        {
            "rootModelIdentifier": "model",
            "itemInfoEntries": {
                "model": {"path": "model.mlmodel"},
                "weights": {"path": "weights"},
            },
        },
    )
    (package / "Data/model.mlmodel").write_bytes(b"model")
    (package / WEIGHTS).write_bytes(b"weights")
    write_json(
        root / "tokenizer.json",
        {
            "version": "1.0",
            "pre_tokenizer": {"type": "Whitespace"},
            "model": {
                "type": "WordLevel",
                "vocab": {"[UNK]": 0, "mock": 1, "ane": 2, "[EOS]": 3},
                "unk_token": "[UNK]",
            },
        },
    )
    write_json(
        root / "tokenizer_config.json", {"chat_template": "{{ messages[-1].content }}"}
    )
    files = []
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        data = path.read_bytes()
        files.append(
            {
                "path": path.relative_to(root).as_posix(),
                "size": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
            }
        )
    manifest = {
        "format": 1,
        "kind": "causal-lm",
        "source": "fixture/tiny",
        "revision": "rev",
        "context": 32,
        "block": 4,
        "state": True,
        "eos": [3],
        "files": files,
        "parts": [
            {
                "package": PACKAGE,
                "prefill": "p",
                "decode": "d",
                "input": "ids",
                "output": "token",
            }
        ],
    }
    write_json(root / ane.MANIFEST, manifest)
    return root, manifest


@pytest.mark.parametrize(
    ("edit", "match"),
    [
        ({"kind": "embedding"}, "causal language model"),
        ({"format": True}, "format 1"),
        ({"state": False}, "state: true"),
        ({"block": 33}, "block exceeds context"),
        ({"block": 0}, "positive Int32 context and block"),
        ({"eos": [2**31]}, "nonnegative Int32"),
        ({"parts": []}, "nonempty parts"),
    ],
)
def test_manifest_refusals(layout_files, edit, match):
    root, manifest = layout_files
    write_json(root / ane.MANIFEST, manifest | edit)
    runtime = Runtime(mode="mock", exports={REPO: root})
    with pytest.raises(ValueError, match=match):
        runtime.inspect(REPO)


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("manifest-size", "manifest size limit"),
        ("file-size", "invalid size"),
        ("mask-size", "implicit mask exceeds"),
        ("rank", "invalid shape"),
        ("dimension", "invalid shape"),
        ("tensor-size", "exceeds 2 GiB"),
        ("aggregate", "aggregate budget"),
        ("rotary", "RoPE frequencies or angles are not finite"),
    ],
)
def test_manifest_allocation_limits(layout_files, case, message):
    root, manifest = layout_files
    part = manifest["parts"][0]
    if case == "file-size":
        manifest["files"][0]["size"] = 8 * 2**30 + 1
    elif case == "mask-size":
        manifest.update(context=2**20, block=2**20)
    elif case in ("rank", "dimension", "tensor-size"):
        shape = {
            "rank": [1] * 9,
            "dimension": [2**20 + 1],
            "tensor-size": [65536, 65536],
        }[case]
        part["outputs"] = {
            "p": [
                {"name": "logits", "role": "logits", "dtype": "fp16", "shape": shape}
            ],
            "d": [{"name": "token", "role": "token", "dtype": "int32", "shape": [1]}],
        }
    elif case == "aggregate":
        manifest["files"] += [
            {"path": f"weights{i}.bin", "sha256": "0" * 64, "size": 8 * 2**30}
            for i in range(9)
        ]
    elif case == "rotary":
        manifest.update(rope_theta=5e-324, head_dim=128)
        part["inputs"] = {
            function: [
                {"name": "ids", "role": "ids", "dtype": "int32", "shape": [1, width]},
                {"name": "cos", "role": "cos", "dtype": "fp16", "shape": [width, 128]},
            ]
            for function, width in (("p", 4), ("d", 1))
        }
    path = root / ane.MANIFEST
    path.write_text(
        json.dumps(manifest) + (" " * 2**20 if case == "manifest-size" else ""),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=message):
        ane.Layout.read(root)


def test_core_ml_fp16_callbacks_borrow_no_buffer_as_a_slice():
    source = Path(__file__).resolve().parents[1] / "backends/ane/src/tensors.rs"
    code = source.read_text(encoding="utf-8").split("#[cfg(test)]", 1)[0]
    assert "from_raw_parts" not in code
    reader = code.split("fn read_fp16", 1)[1].split("getBytesWithHandler", 1)[0]
    assert reader.index("StackBlock::new") < reader.index("array.strides()")


def test_core_ml_prediction_ownership_survives_request_end():
    code = (
        Path(__file__).resolve().parents[1] / "backends/ane/src/model.rs"
    ).read_text(encoding="utf-8")
    # Each part retains its reply state, and each function retains its prediction providers.
    part = code.split("struct PartModels {", 1)[-1].split("}", 1)[0]
    assert "state: Option<Retained<MLState>>" in part
    function = code.split("struct Function {", 1)[-1].split("}", 1)[0]
    assert "last_prediction: Option<(PredictionInputs, Retained<Provider>)>" in function
    assert "last_failed_inputs: Option<PredictionInputs>" in function
    assert "_state: Option<Retained<MLState>>" in code
    session = (
        Path(__file__).resolve().parents[1] / "backends/ane/src/lib.rs"
    ).read_text()
    generate = session.split("fn generate(", 1)[1]
    assert generate.index("part.clear_state()") < generate.index("part.new_state(")


def test_core_ml_unloads_all_models_before_releasing_prediction_resources():
    code = (Path(__file__).resolve().parents[1] / "backends/ane/src/lib.rs").read_text(
        encoding="utf-8"
    )
    close = code.split("pub fn close(&mut self)", 1)[1].split("impl Backend", 1)[0]
    assert close.index("part.unload_models()") < close.index("self.models.clear()")
    assert "impl Drop for Ane" in close and "self.close()" in close


def test_ane_help_and_repository_map(capsys, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["xylo-npu", "run", "--help"])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 0
    assert "including a stop ID" in capsys.readouterr().out
    monkeypatch.setattr(sys, "argv", ["xylo-npu", "doctor", "--help"])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 0
    assert "a Neural Engine" in " ".join(capsys.readouterr().out.split())
    root = Path(__file__).resolve().parents[1]
    assert "stops after prefill" not in (root / "docs/usage.md").read_text(
        encoding="utf-8"
    )
    agents = (root / "AGENTS.md").read_text(encoding="utf-8")
    for name in ("backends/ane", "XYLO_NPU_ANE_FIXTURE", "XYLO_NPU_ANE_HEAD_FIXTURE"):
        assert name in agents


def test_coreml_in_a_legacy_model_name_keeps_its_backend():
    assert Runtime().plugin("fixture/tiny-CoreML-DEEPX").name == "dx-m1"


def test_other_coreml_exports_and_unlisted_files_are_refused(layout_files, tmp_path):
    root, _ = layout_files
    for mode in ("mock", "device"):
        runtime = Runtime(mode=mode, exports={"org/embed-CoreML": tmp_path})
        with pytest.raises(ValueError, match=r"needs ane\.json.*causal language model"):
            runtime.inspect("org/embed-CoreML")
    (root / PACKAGE / "extra.bin").write_bytes(b"not in the manifest")
    with pytest.raises(ValueError, match="extra.bin is not listed"):
        ane.inspect_export(REPO, root, True)


def test_checksum_and_portable_package_paths(layout_files):
    root, manifest = layout_files
    weights = root / PACKAGE / WEIGHTS
    weights.write_bytes(b"changed")
    with pytest.raises(ValueError, match="does not match its SHA-256"):
        ane.inspect_export(REPO, root, True)
    manifest["parts"][0]["package"] = "../part.mlpackage"
    write_json(root / ane.MANIFEST, manifest)
    with pytest.raises(ValueError, match="invalid export path"):
        ane.Layout.read(root)


def test_role_contract_and_logits_only_doctor(layout_files):
    root, manifest = layout_files
    manifest["files"] = {
        item["path"]: {"sha256": item["sha256"], "size": item["size"]}
        for item in manifest["files"]
    }
    manifest.update(rope_theta=10_000.0, head_dim=8, mask="before")
    part = manifest["parts"][0]
    part.update(input="input_ids", output="scores")
    part["inputs"] = {
        phase: [
            {"name": name, "role": role, "dtype": dtype, "shape": shape}
            for name, role, dtype, shape in [
                ("input_ids", "ids", "int32", [1, width]),
                ("step", "pos", "int32", [1]),
                ("causal", "mask", "float16", [1, 1, width, 32]),
                ("write", "write", "fp16", [1, 1, 32, width]),
                ("cos", "cos", "fp16", [1, 1, width, 8]),
                ("sin", "sin", "fp16", [1, 1, width, 4]),
            ]
        ]
        for phase, width in [("prefill", 4), ("decode", 1)]
    }
    part["outputs"] = {
        "prefill": [],
        "decode": [
            {"name": "scores", "role": "logits", "dtype": "fp16", "shape": [1, 32]},
        ],
    }
    write_json(root / ane.MANIFEST, manifest)
    info = ane.inspect_export(REPO, root, True)
    assert (info["mask"], info["token_selection"]) == (
        "before",
        "CPU argmax of FP16 logits",
    )
    for spelling, expected in (
        ("slice", "before"),
        ("write", "through"),
        ("through", "through"),
    ):
        manifest["mask"] = spelling
        write_json(root / ane.MANIFEST, manifest)
        assert ane.Layout.read(root).mask == expected
    part["inputs"]["decode"][3]["role"] = "external_kv"
    write_json(root / ane.MANIFEST, manifest)
    with pytest.raises(ValueError, match="unknown inputs role 'external_kv'"):
        ane.inspect_export(REPO, root, True)


def test_part_without_state_takes_only_hidden(layout_files):
    root, manifest = layout_files
    first = manifest["parts"][0]
    first["output"] = "hidden_out"
    hidden = {"name": "hidden", "role": "hidden", "dtype": "fp16"}
    head = first | {
        "input": "hidden",
        "output": "token",
        "state": False,
        "inputs": {
            phase: [hidden | {"shape": [1, 8, 1, width]}]
            for phase, width in [("p", 4), ("d", 1)]
        },
    }
    manifest["parts"].append(head)
    write_json(root / ane.MANIFEST, manifest)
    assert [part.state for part in ane.Layout.read(root).parts] == [True, False]

    head["inputs"]["d"].append(
        {"name": "pos", "role": "pos", "dtype": "int32", "shape": [1]}
    )
    write_json(root / ane.MANIFEST, manifest)
    with pytest.raises(ValueError, match="d needs hidden as its only input"):
        ane.Layout.read(root)
    head["state"] = "no"
    write_json(root / ane.MANIFEST, manifest)
    with pytest.raises(ValueError, match="true or false as state"):
        ane.Layout.read(root)
    manifest["parts"] = [first | {"state": False}]
    write_json(root / ane.MANIFEST, manifest)
    with pytest.raises(ValueError, match="needs a part with state"):
        ane.Layout.read(root)


def test_doctor_inventory_and_mock_generation(layout_files, monkeypatch):
    root, _ = layout_files
    mock = Runtime(mode="mock", exports={REPO: root})
    info = mock.inspect(REPO)
    assert info["artifact"]["parts"] == 1
    assert info["artifact"]["compute_units"] == "CPU and Neural Engine"
    assert (info["device"], info["placement"]) == ("mock:0", "mock")
    answer = mock.chat(REPO, MESSAGES, max_new=3)
    assert (answer.text, answer.token_ids, answer.finish_reason) == (
        "mock ane",
        [1, 2, 3],
        "stop",
    )
    assert Runtime(mode="mock").chat(REPO, MESSAGES).text == "mock ane"

    if sys.platform != "darwin":
        assert "ane" not in FEATURES
        assert not hasattr(_core, "Ane")
    monkeypatch.setattr(ane.sys, "platform", "linux")
    runtime = Runtime(exports={REPO: root})
    entry = next(
        item for item in runtime.inventory()["backends"] if item["backend"] == "ane"
    )
    assert entry["devices"] == [] and "macOS" in entry["reason"]
    assert runtime.inspect(REPO)["reason"] == entry["reason"]
    with pytest.raises(RuntimeError, match="built only for macOS") as error:
        runtime.resolve(REPO)
    assert diagnostic(error.value)["code"] == "unavailable"
    with pytest.raises(RuntimeError, match="has no simulator"):
        Runtime(mode="sim", exports={REPO: root}).resolve(REPO)


def test_core_ml_without_neural_engine_is_unavailable(monkeypatch):
    reason = "Core ML reports no available Neural Engine."
    monkeypatch.setattr(ane.exports, "cached", lambda *_: None)
    monkeypatch.setattr(ane.sys, "platform", "darwin")
    monkeypatch.setattr(_core, "Ane", object(), raising=False)
    monkeypatch.setattr(_core, "ane_available", lambda: False, raising=False)
    monkeypatch.setattr(_core, "ane_unavailable_reason", lambda: reason, raising=False)
    runtime = Runtime()
    row = next(r for r in runtime.inventory()["backends"] if r["backend"] == "ane")
    assert row["devices"] == []
    assert row["reason"] == reason
    with pytest.raises(RuntimeError, match="no available Neural Engine") as error:
        runtime.resolve(REPO)
    assert diagnostic(error.value)["code"] == "unavailable"


def compiled_fixture(path, code=b"code"):
    path.mkdir(parents=True)
    (path / "model.mil").write_bytes(code)
    (path / "coremldata.bin").write_bytes(b"data")
    return path


def test_cache_commits_only_completed_verified_packages(layout_files, tmp_path):
    root, manifest = layout_files
    layout = ane.Layout.read(root)
    cache = tmp_path / "cache"

    def broken(source):
        assert not list(cache.glob("*.mlmodelc"))
        raise RuntimeError("compilation failed")

    with pytest.raises(RuntimeError, match="compilation failed"):
        ane.cached_package(root, layout, PACKAGE, cache, broken)
    assert list(cache.iterdir()) == []

    calls = []

    def compile_fixture(source):
        weights = (source / WEIGHTS).read_bytes()
        calls.append(weights)
        return compiled_fixture(source.with_suffix(".mlmodelc"), weights)

    def cached(layout):
        return ane.cached_package(root, layout, PACKAGE, cache, compile_fixture).path

    first = cached(layout)
    assert len(first.stem) == 64
    assert cached(layout) == first
    assert calls == [b"weights"]
    data = b"changed"
    (root / PACKAGE / WEIGHTS).write_bytes(data)
    for file in manifest["files"]:
        if file["path"].endswith("weights.bin"):
            file["sha256"] = hashlib.sha256(data).hexdigest()
    write_json(root / ane.MANIFEST, manifest)
    second = cached(ane.Layout.read(root))
    assert second != first
    assert (first / "model.mil").read_bytes() == b"weights"
    assert (second / "model.mil").read_bytes() == data
    assert set(cache.iterdir()) == {first, second}


def test_cache_concurrent_publish_and_hub_blob_links(layout_files, tmp_path):
    root, _ = layout_files
    hub = tmp_path / "models--fixture--tiny-CoreML"
    export = hub / "snapshots" / "revision"
    export.parent.mkdir(parents=True)
    root.rename(export)
    blob = hub / "blobs" / "hash"
    blob.parent.mkdir()
    weights = export / PACKAGE / WEIGHTS
    weights.rename(blob)
    weights.symlink_to(blob)
    layout = ane.Layout.read(export)
    ane.inspect_export(REPO, export, True)

    gate = Barrier(2, timeout=5)
    cache = tmp_path / "cache"

    def compile_fixture(source):
        staged = source / WEIGHTS
        assert not staged.is_symlink()
        assert staged.read_bytes() == b"weights"
        compiled = compiled_fixture(source.with_suffix(".mlmodelc"))
        gate.wait()
        return compiled

    def run():
        return ane.cached_package(export, layout, PACKAGE, cache, compile_fixture).path

    with ThreadPoolExecutor(2) as pool:
        jobs = [pool.submit(run) for _ in range(2)]
        a, b = [job.result(10) for job in jobs]
    assert a == b
    assert list(cache.iterdir()) == [a]


def test_cache_disjoins_nested_source_and_result(layout_files, tmp_path):
    root, manifest = layout_files
    nested = "result.mlmodelc/" + PACKAGE
    (root / nested).parent.mkdir(parents=True)
    (root / PACKAGE).rename(root / nested)
    manifest["parts"][0]["package"] = nested
    for entry in manifest["files"]:
        if entry["path"].startswith(PACKAGE + "/"):
            entry["path"] = "result.mlmodelc/" + entry["path"]
    write_json(root / ane.MANIFEST, manifest)

    def compile_fixture(source):
        return compiled_fixture(source.with_suffix(".mlmodelc"))

    cache = tmp_path / "cache"
    entry = ane.cached_package(
        root, ane.Layout.read(root), nested, cache, compile_fixture
    ).path
    assert (entry / "coremldata.bin").is_file()
    assert not (entry / "blocks").exists()


def test_cache_rebuilds_the_old_nested_entry(layout_files, tmp_path):
    root, _ = layout_files
    cache = tmp_path / "cache"
    layout = ane.Layout.read(root)
    calls = []

    def compile_fixture(source):
        calls.append(source)
        return compiled_fixture(source.with_suffix(".mlmodelc"))

    entry = ane.cached_package(root, layout, PACKAGE, cache, compile_fixture).path
    old = cache / "old"
    entry.rename(old)
    entry.mkdir()
    nested = entry / "blocks"
    nested.mkdir()
    old.rename(nested / "part.mlmodelc")
    assert (
        ane.cached_package(root, layout, PACKAGE, cache, compile_fixture).path == entry
    )
    assert (
        ane.cached_package(root, layout, PACKAGE, cache, compile_fixture).path == entry
    )
    assert len(calls) == 2
    assert (entry / "model.mil").is_file()
    assert list(cache.iterdir()) == [entry]


@pytest.mark.parametrize(
    "fault", ["cached", "permanent", "fresh", "source", "concurrent", "other"]
)
def test_native_rebuilds_a_rejected_cached_package(
    layout_files, tmp_path, monkeypatch, fault
):
    root, _ = layout_files
    cache = tmp_path / "cache"
    unrelated = compiled_fixture(cache / "unrelated.mlmodelc")
    model = ane.AneModel(root, ane.DEVICE)
    compiled, loaded, closed = [], [], []

    class CompiledLoadError(RuntimeError):
        pass

    def compile_fixture(source):
        assert source != root / PACKAGE
        weights = (source / WEIGHTS).read_bytes()
        assert weights == b"weights"
        compiled.append(weights)
        return compiled_fixture(source.with_suffix(".mlmodelc"), weights)

    if fault != "fresh":
        ane.cached_package(root, model.layout, PACKAGE, cache, compile_fixture)
        (cached,) = (entry for entry in cache.iterdir() if entry != unrelated)
        (cached / "model.mil").write_bytes(b"damaged")
        assert ane.compiled_layout(cached)
        compiled.clear()
    if fault == "source":
        (root / PACKAGE / WEIGHTS).write_bytes(b"damaged")

    class Native:
        def __init__(self, parts, *args, **kwargs):
            self.path = parts[0][0]

        def load_artifact(self, repo):
            data = (self.path / "model.mil").read_bytes()
            loaded.append(data)
            if fault == "other":
                raise ValueError("wrong Core ML state layout")
            if data == b"damaged" or fault in ("permanent", "fresh"):
                if fault == "concurrent":
                    self.path.rename(tmp_path / "previous.mlmodelc")
                    compiled_fixture(self.path, b"weights")
                error = CompiledLoadError(f"cannot load {data.decode()}")
                error.compiled_path = self.path
                raise error
            return []

        def close(self):
            closed.append(self.path)

    monkeypatch.setattr(ane, "_cache_root", lambda: cache)
    monkeypatch.setattr(ane, "unavailable_reason", lambda _: None)
    monkeypatch.setattr(model, "memory_budget", lambda _: ane.Budget(100, 1, 0, 1))
    monkeypatch.setattr(_core, "ane_compile_package", compile_fixture, raising=False)
    monkeypatch.setattr(_core, "AneCompiledLoadError", CompiledLoadError, raising=False)
    monkeypatch.setattr(_core, "Ane", Native, raising=False)

    if fault in ("permanent", "fresh"):
        with pytest.raises(CompiledLoadError, match="cannot load weights"):
            model.load_artifact(REPO)
    elif fault == "source":
        with pytest.raises(ValueError, match="SHA-256"):
            model.load_artifact(REPO)
    elif fault == "other":
        with pytest.raises(ValueError, match="wrong Core ML state layout"):
            model.load_artifact(REPO)
    else:
        model.load_artifact(REPO)
        assert model.native is not None
        assert compiled == ([] if fault == "concurrent" else [b"weights"])

    assert (
        loaded
        == {
            "cached": [b"damaged", b"weights"],
            "permanent": [b"damaged", b"weights"],
            "fresh": [b"weights"],
            "source": [b"damaged"],
            "concurrent": [b"damaged", b"weights"],
            "other": [b"damaged"],
        }[fault]
    )
    assert len(compiled) == int(fault in ("cached", "permanent", "fresh"))
    assert len(closed) == int(fault not in ("fresh", "other"))
    assert (unrelated / "model.mil").read_bytes() == b"code"
    assert all(entry.suffix == ".mlmodelc" for entry in cache.iterdir())
    if fault == "source":
        assert not cached.exists()
    model.close()


@pytest.mark.parametrize(
    "item", ["../outside", "/absolute", "model-not-listed.mlmodel"]
)
def test_inner_manifest_needs_local_declared_items(layout_files, item):
    root, manifest = layout_files
    name = f"{PACKAGE}/Manifest.json"
    contents = json.loads((root / name).read_text(encoding="utf-8"))
    contents["itemInfoEntries"]["model"]["path"] = item
    write_json(root / name, contents)
    data = (root / name).read_bytes()
    entry = next(e for e in manifest["files"] if e["path"] == name)
    entry.update(size=len(data), sha256=hashlib.sha256(data).hexdigest())
    write_json(root / ane.MANIFEST, manifest)
    with pytest.raises(ValueError, match="invalid export path|unlisted package item"):
        ane.inspect_export(REPO, root, True)


def test_fetch_reads_literal_manifest_filenames(
    layout_files, monkeypatch, capsys, tmp_path
):
    root, manifest = layout_files
    target = tmp_path / "local"
    name = "notes[*]?.txt"
    manifest["files"].append({"path": name, "sha256": "0" * 64, "size": 0})
    write_json(root / ane.MANIFEST, manifest)
    calls = []

    class Hub:
        @staticmethod
        def hf_hub_download(repo, filename, *, revision, local_dir):
            calls.append((repo, filename, revision, local_dir))
            return (local_dir or root) / filename

        @staticmethod
        def snapshot_download(*args, **kwargs):
            if kwargs["allow_patterns"] == [ane.MANIFEST]:
                return root
            pytest.fail(
                f"manifest filenames became Hub patterns: {kwargs['allow_patterns']}"
            )

    monkeypatch.setattr(ane.exports, "_hub", Hub)
    monkeypatch.setattr(
        sys, "argv", ["xylo-npu", "fetch", REPO, "--local-dir", str(target)]
    )
    main()
    assert capsys.readouterr().out.strip() == str(target)
    assert calls[:2] == [
        (REPO, ane.MANIFEST, None, None),
        (REPO, ane.MANIFEST, root.name, target),
    ]
    assert [call[1] for call in calls[2:]] == [e["path"] for e in manifest["files"]]
    assert all(call[2:] == (root.name, target) for call in calls[2:])


@contextmanager
def listening(runtime):
    with server(runtime, [REPO], 0) as httpd:

        def handle():
            try:
                httpd.serve_forever(poll_interval=0.05)
            finally:
                runtime.close()

        worker = Thread(target=handle)
        worker.start()
        try:
            yield httpd.server_port
        finally:
            httpd.shutdown()
            worker.join(timeout=5)
            assert not worker.is_alive()


def payload():
    return json.dumps(
        {"model": REPO, "messages": MESSAGES, "max_tokens": 6, "stream": True}
    ).encode()


def request(conn):
    conn.request(
        "POST", "/v1/chat/completions", payload(), {"Content-Type": "application/json"}
    )
    return conn.getresponse()


@pytest.fixture(params=["mock", "native"])
def serve_ane(request, monkeypatch, tmp_path):
    if request.param == "mock":
        return Runtime(mode="mock", keep_loaded=True), ane.AneMock, "mock a"
    fixture = os.environ.get("XYLO_NPU_ANE_FIXTURE")
    if not fixture:
        pytest.skip(
            "set XYLO_NPU_ANE_FIXTURE to the generated Core ML fixture on macOS"
        )
    monkeypatch.setenv("XYLO_NPU_ANE_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("XYLO_NPU_ANE_PLAN", "1")
    return (
        Runtime(keep_loaded=True, exports={REPO: Path(fixture)}),
        ane.AneModel,
        "l a m l m a",
    )


def test_stream_and_client_leaves_mid_reply(serve_ane, monkeypatch, capfd):
    runtime, session, answer = serve_ane
    reached = Event()
    left = Event()
    decode = session.decode_text
    calls = 0

    def wait_for_leave(self, token):
        nonlocal calls
        calls += 1
        if calls == 2:
            reached.set()
            assert left.wait(5)
        return decode(self, token)

    monkeypatch.setattr(session, "decode_text", wait_for_leave)
    with listening(runtime) as port:
        sock = socket.create_connection(("127.0.0.1", port), timeout=10)
        response = HTTPResponse(sock)
        try:
            body = payload()
            sock.sendall(
                b"POST /v1/chat/completions HTTP/1.0\r\nContent-Type: application/json\r\n"
                + f"Content-Length: {len(body)}\r\n\r\n".encode()
                + body
            )
            response.begin()
            assert response.status == 200
            assert response.readline().startswith(b"data: ")
            assert reached.wait(5)
            # Force a TCP reset while the handler is between tokens.
            sock.setsockopt(
                socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0)
            )
        finally:
            response.close()
            sock.close()
            left.set()
        second = HTTPConnection("127.0.0.1", port, timeout=10)
        try:
            response = request(second)
            assert response.status == 200
            lines = [
                line.removeprefix(b"data: ").strip()
                for line in response
                if line.strip()
            ]
            assert lines.pop() == b"[DONE]"
            choices = [json.loads(line)["choices"][0] for line in lines]
            assert (
                "".join(choice["delta"].get("content", "") for choice in choices)
                == answer
            )
            assert choices[-1]["finish_reason"] == "length"
        finally:
            second.close()
    stderr = capfd.readouterr().err
    assert "BrokenPipeError" in stderr or "ConnectionResetError" in stderr
    if session is ane.AneModel:
        assert stderr.count("ane Core ML plan") == 1


def test_native_state_and_context(monkeypatch, tmp_path, capfd):
    fixture = os.environ.get("XYLO_NPU_ANE_FIXTURE")
    if not fixture:
        pytest.skip(
            "set XYLO_NPU_ANE_FIXTURE to the generated Core ML fixture on macOS"
        )
    monkeypatch.setenv("XYLO_NPU_ANE_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("XYLO_NPU_ANE_PLAN", "1")
    runtime = Runtime(keep_loaded=True, exports={REPO: Path(fixture)})
    try:
        reply = runtime.chat(REPO, MESSAGES, max_new=6)
        assert reply.token_ids == NATIVE_IDS
        assert reply.placement == "hybrid"
        with pytest.raises(ValueError, match="exceeds context"):
            runtime.chat(REPO, MESSAGES, max_new=25)
        assert runtime.chat(REPO, MESSAGES, max_new=6) == reply
        short = [{"role": "user", "content": "a"}]
        assert runtime.chat(REPO, short, max_new=1).token_ids == [9]
        assert len(list((tmp_path / "cache").glob("*/*.mlmodelc"))) == 2
    finally:
        runtime.close()
    (report,) = [
        line
        for line in capfd.readouterr().err.splitlines()
        if line.startswith("ane Core ML plan")
    ]
    plans = json.loads(report.split(") ", 1)[1])
    assert [(p["part"], p["phase"]) for p in plans] == [
        (0, "prefill"),
        (0, "decode"),
        (1, "prefill"),
        (1, "decode"),
    ]
    for plan in plans:
        if "unavailable" in plan:
            assert plan["unavailable"]
        else:
            assert plan["cpu"] + plan["neural_engine"] + plan["unknown"] > 0


def assert_ane_placement(plan):
    assert "unavailable" not in plan, plan
    assert plan["unknown"] == 0, plan
    assert plan["neural_engine"] > 0, plan


def test_placement_check_rejects_cpu_only_and_unavailable_plans():
    for plan in (
        {"cpu": 50, "neural_engine": 0, "unknown": 0},
        {"cpu": 0, "neural_engine": 50, "unknown": 1},
        {"unavailable": "function missing"},
    ):
        with pytest.raises(AssertionError):
            assert_ane_placement(plan)
    assert_ane_placement({"cpu": 1, "neural_engine": 50, "unknown": 0})


def test_native_alternates_prefill_and_decode(monkeypatch, tmp_path):
    fixture = os.environ.get("XYLO_NPU_ANE_FIXTURE")
    if not fixture:
        pytest.skip(
            "set XYLO_NPU_ANE_FIXTURE to the generated Core ML fixture on macOS"
        )
    monkeypatch.setenv("XYLO_NPU_ANE_CACHE", str(tmp_path / "cache"))
    prompt = [{"role": "user", "content": "a b c d e"}]
    runtime = Runtime(keep_loaded=True, exports={REPO: Path(fixture)})
    try:
        # Each reply performs one prefill and one decode call per part, 1,000 calls per part.
        for _ in range(500):
            assert runtime.chat(REPO, prompt, max_new=1).token_ids == [3]
    finally:
        runtime.close()


def test_native_budget_and_prompt_token_bounds(monkeypatch, tmp_path):
    fixture = os.environ.get("XYLO_NPU_ANE_FIXTURE")
    if not fixture:
        pytest.skip(
            "set XYLO_NPU_ANE_FIXTURE to the generated Core ML fixture on macOS"
        )
    monkeypatch.setenv("XYLO_NPU_ANE_CACHE", str(tmp_path / "cache"))
    model = ane.AneModel(Path(fixture), ane.DEVICE)
    try:
        estimate = model.memory_budget(REPO)
        model.load_artifact(REPO)
        actual = model.memory_budget(REPO)
        assert actual.kv_cache == 512
        assert actual.workspace >= estimate.workspace + 4 * actual.kv_cache
        streamed = []
        with pytest.raises(
            ValueError, match="token ID 18 is outside Core ML vocabulary"
        ):
            model.generate([18], [], 1, streamed.append)
        assert streamed == []
    finally:
        model.close()

    cap = sum(actual[1:]) - 1
    assert sum(estimate[1:]) < cap
    monkeypatch.setattr(_core, "ane_physical_memory", lambda: cap)
    model = ane.AneModel(Path(fixture), ane.DEVICE)
    try:
        with pytest.raises(_core.BudgetError, match="kv_cache=512"):
            model.load_artifact(REPO)
    finally:
        model.close()


@pytest.mark.parametrize(
    ("fault", "prompt", "error", "message"),
    [
        ("prefill-inf", "a b c d e", RuntimeError, r"not finite in logits \(prefill"),
        ("padded-prefill-inf", "a", RuntimeError, r"not finite in logits \(prefill"),
        ("decode-nan", "a", RuntimeError, r"not finite in logits \(decode"),
        ("bad-token", "a", RuntimeError, "invalid token 25 for vocabulary of 18"),
        ("wrong-state", "a", ValueError, "Core ML state layout disagrees"),
    ],
)
def test_native_invalid_exports(monkeypatch, tmp_path, fault, prompt, error, message):
    fixtures = os.environ.get("XYLO_NPU_ANE_FAULT_FIXTURES")
    if not fixtures:
        pytest.skip("set XYLO_NPU_ANE_FAULT_FIXTURES to the fault fixture directory")
    monkeypatch.setenv("XYLO_NPU_ANE_CACHE", str(tmp_path / "cache"))
    runtime = Runtime(exports={REPO: Path(fixtures) / fault})
    chunks = []
    try:
        with pytest.raises(error, match=message):
            runtime.chat(
                REPO,
                [{"role": "user", "content": prompt}],
                max_new=1,
                stream=chunks.append,
            )
        assert chunks == []
    finally:
        runtime.close()


def test_native_head_without_state_and_values_that_are_not_finite(
    monkeypatch, tmp_path
):
    fixture = os.environ.get("XYLO_NPU_ANE_HEAD_FIXTURE")
    if not fixture:
        pytest.skip(
            "set XYLO_NPU_ANE_HEAD_FIXTURE to the Core ML fixture with a stateless head"
        )
    monkeypatch.setenv("XYLO_NPU_ANE_CACHE", str(tmp_path / "cache"))
    runtime = Runtime(keep_loaded=True, exports={REPO: Path(fixture)})
    try:
        reply = runtime.chat(REPO, MESSAGES, max_new=6)
        assert reply.token_ids == HEAD_IDS
        # An unknown word has ID 0, for which the first part returns infinity: once in decode,
        # once at the start of a prefill block, where the last row and its logits stay finite.
        for prompt, function in [("zzz", "decode"), ("zzz a b c d", "prefill")]:
            with pytest.raises(
                RuntimeError, match=f"not finite in hidden_out .{function}"
            ):
                runtime.chat(REPO, [{"role": "user", "content": prompt}], max_new=2)
        assert runtime.chat(REPO, MESSAGES, max_new=6) == reply
    finally:
        runtime.close()


@pytest.mark.parametrize("end", ["immediate", "idle", "cancelled", "invalid-output"])
def test_native_prediction_lifetimes(monkeypatch, tmp_path, end):
    fixture = os.environ.get("XYLO_NPU_ANE_HEAD_FIXTURE")
    if not fixture:
        pytest.skip(
            "set XYLO_NPU_ANE_HEAD_FIXTURE to the legacy stateless-head fixture"
        )
    monkeypatch.setenv("XYLO_NPU_ANE_CACHE", str(tmp_path / "cache"))
    model = ane.AneModel(Path(fixture), ane.DEVICE)
    model.load_artifact(REPO)
    ids = model.prepare(MESSAGES).tokens
    for pause in (5, 0):
        streamed = []
        assert model.generate(ids, [], 6, streamed.append) == streamed == HEAD_IDS
        if pause:
            sleep(pause)
    if end == "cancelled":
        cancelled = []

        def cancel(token):
            cancelled.append(token)
            raise InterruptedError("stream cancelled")

        with pytest.raises(InterruptedError, match="stream cancelled"):
            model.generate(ids, [], 6, cancel)
        assert cancelled == HEAD_IDS[:1]
    elif end == "invalid-output":
        streamed = []
        with pytest.raises(RuntimeError, match=r"not finite in hidden_out \(prefill"):
            model.generate([0, 2, 3, 4, 5], [], 2, streamed.append)
        assert not streamed
    if end != "immediate":
        sleep(5)
        if end in {"cancelled", "invalid-output"}:
            streamed = []
            assert model.generate(ids, [], 6, streamed.append) == streamed == HEAD_IDS
        model.close()
    del model
    sleep(5)


def test_native_weighted_head_ignores_only_padding(monkeypatch, tmp_path):
    fixture = os.environ.get("XYLO_NPU_ANE_WEIGHTED_FIXTURE")
    if not fixture:
        pytest.skip("set XYLO_NPU_ANE_WEIGHTED_FIXTURE to the weighted-head fixture")
    monkeypatch.setenv("XYLO_NPU_ANE_CACHE", str(tmp_path / "cache"))
    model = ane.AneModel(Path(fixture), ane.DEVICE)
    try:
        model.load_artifact(REPO)
        for prompt, expected in [([2], [4]), ([2, 3, 4], [6, 11]), ([2, 3, 4, 5], [7])]:
            streamed = []
            assert (
                model.generate(prompt, [], len(expected), streamed.append)
                == streamed
                == expected
            )
        # The first hidden row is non-finite and valid, although the head selects row 1.
        streamed = []
        with pytest.raises(RuntimeError, match=r"not finite in hidden_out \(prefill"):
            model.generate([0, 3], [], 1, streamed.append)
        assert not streamed
    finally:
        model.close()


def assert_replay_parity(result, steps):
    assert not result["errors"]
    assert len(result["padded_ids"]) == len(result["decode_ids"]) == steps
    assert result["padded_ids"] == result["decode_ids"]
    assert len(result["rows"]) == steps + 1
    for step, row in enumerate(result["rows"]):
        assert row["finite"] is True and 0 <= row["kl"] <= 0.02, (step, row)
        if "argmax_difference" in row:
            choices = row["argmax_difference"]
            assert choices["padded"]["token"] != choices["decode"]["token"], (step, row)
            if step < steps:
                assert choices["decode"]["token"] == result["decode_ids"][step], (
                    step,
                    row,
                )
            for winner, other in (("padded", "decode"), ("decode", "padded")):
                probability = f"{winner}_probability"
                best, runner_up = (
                    choices[winner][probability],
                    choices[other][probability],
                )
                assert 0 <= runner_up <= best <= 1, (step, row)
                assert best - runner_up <= 0.05, (step, row)


@pytest.mark.parametrize(
    "fault", [None, "gap", "kl", "nan", "different-input", "short"]
)
def test_replay_parity_gate(fault):
    first = {
        "finite": True,
        "kl": 0.0005,
        "argmax_difference": {
            "padded": {
                "token": 6,
                "padded_probability": 0.42,
                "decode_probability": 0.40,
            },
            "decode": {
                "token": 7,
                "padded_probability": 0.40,
                "decode_probability": 0.43,
            },
        },
    }
    result = {
        "errors": {},
        "decode_ids": [7],
        "padded_ids": [7],
        "rows": [first, {"finite": True, "kl": 0.02}],
        "free_running": {"padded_ids": [6], "decode_ids": [7], "first_token_split": 0},
    }
    if fault == "gap":
        first["argmax_difference"]["padded"]["padded_probability"] = 0.46
    elif fault == "kl":
        result["rows"][1]["kl"] = 0.02001
    elif fault == "nan":
        result["rows"][1]["kl"] = float("nan")
    elif fault == "different-input":
        result["padded_ids"] = [6]
    elif fault == "short":
        result["rows"].pop()

    if fault is None:
        assert_replay_parity(result, 1)
    else:
        with pytest.raises(AssertionError):
            assert_replay_parity(result, 1)


def test_native_partial_prefill_matches_decode_reference(monkeypatch, tmp_path, capfd):
    fixture = os.environ.get("XYLO_NPU_ANE_PARTIAL_FIXTURE")
    prompts = os.environ.get("XYLO_NPU_ANE_PARTIAL_PROMPTS")
    results = os.environ.get("XYLO_NPU_ANE_PARTIAL_RESULTS")
    if not (fixture and prompts and results):
        pytest.skip(
            "set the partial-prefill package, prompts and Core ML reference results"
        )
    data = json.loads(Path(prompts).read_text(encoding="utf-8"))
    report = json.loads(Path(results).read_text(encoding="utf-8"))
    monkeypatch.setenv("XYLO_NPU_ANE_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("XYLO_NPU_ANE_PLAN", "1")
    model = ane.AneModel(Path(fixture), ane.DEVICE)
    try:
        assert model.layout.partial_prefill
        assert report["units"] == "CPU_AND_NE"
        assert Path(report["package"]).resolve() == model.root.resolve()
        assert report["context"] == model.layout.context
        assert report["pass"] is True, report["errors"]
        steps = dict.fromkeys(data["cases"], 16) | {
            "end-overflow-then-16-decodes": 16,
            "end-overflow-alternate-padding": 16,
            "end-overflow-then-second-padded-prefill": 14,
            "start-at-final-slot": 0,
        }
        assert report["cases"].keys() == steps.keys()
        for case, count in steps.items():
            assert_replay_parity(report["cases"][case], count)
        for part in model.layout.parts:
            for function in part.functions:
                plan = report["plan"][part.package][function.name]
                unmapped = [
                    op
                    for op in plan["no_preferred_device"]
                    if op.rsplit(".", 1)[-1] != "const"
                    and not op.rsplit(".", 1)[-1].startswith("constexpr_")
                ]
                assert_ane_placement(
                    {
                        "neural_engine": plan["ops"].get("NeuralEngine", 0),
                        "unknown": len(unmapped),
                    }
                )
                assert plan["ops"].keys() <= {"CPU", "NeuralEngine"}
        model.load_artifact(REPO)
        (runtime_plan,) = [
            line.split(") ", 1)[1]
            for line in capfd.readouterr().err.splitlines()
            if line.startswith("ane Core ML plan")
        ]
        plans = json.loads(runtime_plan)
        assert [(p["part"], p["phase"]) for p in plans] == [
            (index, phase)
            for index in range(len(model.layout.parts))
            for phase in ("prefill", "decode")
        ]
        for plan in plans:
            assert_ane_placement(plan)
        for case in (
            "plain-1",
            "plain-60",
            "plain-64",
            "plain-65",
            "plain-129",
            "chat_en-60",
        ):
            reference = report["cases"][case]
            choices = {reference["decode_ids"][0]}
            if difference := reference["rows"][0].get("argmax_difference"):
                choices.add(difference["padded"]["token"])
            # The runtime and this reference use the same padded prefill path.
            free_run = reference["free_running"]
            assert free_run["padded_error"] is None, (case, free_run["padded_error"])
            expected = free_run["padded_ids"]
            assert len(expected) == 16 and expected[0] in choices, case
            streamed = []
            tokens = model.generate(data["cases"][case]["ids"], [], 16, streamed.append)
            assert streamed == tokens, case
            assert tokens == expected, case
    finally:
        model.close()


@pytest.mark.parametrize("missing", ["output", "stop"])
def test_native_ids_must_exist_in_the_tokenizer(layout_files, missing):
    root, _ = layout_files
    model = ane.AneModel(root, "mock:0")
    model.load_artifact(REPO)
    fed_back = []

    class Native:
        def generate(self, tokens, stops, max_new, emit):
            # A logits row can have more entries than the tokenizer.
            selected = 4 if missing == "output" else 1
            emit(selected)
            fed_back.append(selected)
            return [selected]

    model.native = Native()
    chunks = []

    def emit(token):
        chunks.append(model.decode_text(token))

    stops = [4] if missing == "stop" else [3]
    with pytest.raises(RuntimeError, match=r"ID 4 .*tokenizer"):
        model.generate([1], stops, 1, emit)
    assert not chunks and not fed_back
