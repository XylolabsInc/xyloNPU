# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

import json
from copy import deepcopy

import pytest
from xylo_npu.plugins._ane_manifest import MANIFEST, Layout


def tensor(role, shape, dtype="fp16", *, name=None):
    return {"name": name or role, "role": role, "shape": shape, "dtype": dtype}


@pytest.fixture
def manifest():
    block, context = 64, 2047
    parts = []
    for i in range(3):
        part = {
            "package": f"part-{i:02}.mlpackage",
            "prefill": "prefill",
            "decode": "decode",
            "state": i < 2,
            "input": "ids" if i == 0 else "hidden",
            "output": "hidden_out" if i < 2 else "token",
            "inputs": {},
            "outputs": {},
        }
        for phase, width in (("prefill", block), ("decode", 1)):
            hidden = tensor("hidden", [1, 32, 1, width])
            if i == 2:
                part["inputs"][phase] = [hidden]
                if phase == "prefill":
                    part["inputs"][phase].append(tensor("last", [1, 1, 1, block]))
                part["outputs"][phase] = [
                    tensor("token", [1], "int32"),
                    tensor("logits", [1, 1, 18]),
                ]
                continue
            part["inputs"][phase] = [
                tensor("ids", [1, width], "int32") if i == 0 else hidden,
                tensor("pos", [1], "int32"),
                tensor("mask", [1, 1, width, context]),
            ]
            part["outputs"][phase] = [
                tensor("hidden", [1, 32, 1, width], name="hidden_out")
            ]
        parts.append(part)
    names = [
        "tokenizer.json",
        "tokenizer_config.json",
        *(p["package"] + "/Manifest.json" for p in parts),
    ]
    return {
        "format": 1,
        "kind": "causal-lm",
        "source": "fixture/partial",
        "revision": "r1",
        "state": True,
        "block": block,
        "context": context,
        "mask": "before",
        "partial_prefill": True,
        "prefill_selection": "head_weighted",
        "eos": [1],
        "parts": parts,
        "files": {name: {"size": 2, "sha256": "0" * 64} for name in names},
    }


def read_layout(tmp_path, manifest):
    (tmp_path / MANIFEST).write_text(json.dumps(manifest), encoding="utf-8")
    return Layout.read(tmp_path)


def test_partial_prefill_layout(manifest, tmp_path):
    layout = read_layout(tmp_path, manifest)
    assert layout.partial_prefill
    assert layout.context == 2047
    assert [p.state for p in layout.parts] == [True, True, False]
    assert layout.parts[1].functions[0].outputs[0].shape == (1, 32, 1, 64)
    assert layout.parts[2].functions[0].inputs[0].shape == (1, 32, 1, 64)
    assert layout.parts[2].functions[0].inputs[1] == (
        "last",
        "last",
        "fp16",
        (1, 1, 1, 64),
    )
    assert len(layout.parts[2].functions[1].inputs) == 1
    assert not layout.cpu_argmax()


def test_last_is_bound_by_role(manifest, tmp_path):
    manifest["parts"][2]["inputs"]["prefill"][1]["name"] = "row_weights"
    inputs = read_layout(tmp_path, manifest).parts[2].functions[0].inputs
    assert inputs[1].name == "row_weights"


def test_integer_gather_contract_is_rejected(manifest, tmp_path):
    del manifest["prefill_selection"]
    manifest["parts"][1]["inputs"]["prefill"].append(tensor("last", [1], "int32"))
    manifest["parts"][1]["outputs"]["prefill"][0]["shape"][-1] = 1
    manifest["parts"][2]["inputs"]["prefill"].pop()
    manifest["parts"][2]["inputs"]["prefill"][0]["shape"][-1] = 1
    with pytest.raises(ValueError, match="needs prefill_selection.*head_weighted"):
        read_layout(tmp_path, manifest)


@pytest.mark.parametrize("explicit", [True, False])
def test_legacy_layout_still_uses_full_width(manifest, tmp_path, explicit):
    del manifest["prefill_selection"]
    manifest["partial_prefill"] = False
    if not explicit:
        del manifest["partial_prefill"]
    manifest["parts"][2]["inputs"]["prefill"].pop()
    assert not read_layout(tmp_path, manifest).partial_prefill


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("partial_prefill", 1, "must be true or false"),
        ("partial_prefill", False, "head_weighted needs partial_prefill"),
        ("mask", "through", "needs a before mask"),
        ("context", 2**31 - 1, "Int32 physical cache size"),
        ("prefill_selection", "gathered", "unsupported prefill_selection"),
        ("prefill_selection", None, "unsupported prefill_selection"),
    ],
)
def test_invalid_partial_prefill_capability(manifest, tmp_path, key, value, message):
    manifest[key] = value
    with pytest.raises(ValueError, match=message):
        read_layout(tmp_path, manifest)


@pytest.mark.parametrize(
    ("part", "io", "phase", "slot", "key", "value", "message"),
    [
        (2, "inputs", "prefill", -1, "dtype", "int32", "needs fp16"),
        (2, "inputs", "prefill", -1, "shape", [1, 1, 1, 1], "wrong shape for last"),
        (1, "outputs", "prefill", 0, "shape", [1, 32, 1, 1], "wrong hidden shape"),
        (2, "inputs", "prefill", 0, "shape", [1, 32, 1, 1], "wrong hidden shape"),
        (2, "outputs", "prefill", 0, "name", "out", "output roles do not match"),
    ],
)
def test_invalid_partial_prefill_roles(
    manifest, tmp_path, part, io, phase, slot, key, value, message
):
    manifest["parts"][part][io][phase][slot][key] = value
    with pytest.raises(ValueError, match=message):
        read_layout(tmp_path, manifest)


@pytest.mark.parametrize(("part", "phase"), [(2, "decode"), (1, "prefill")])
def test_last_is_only_bound_on_head_prefill(manifest, tmp_path, part, phase):
    manifest["parts"][part]["inputs"][phase].append(tensor("last", [1, 1, 1, 64]))
    with pytest.raises(ValueError, match="last input belongs to the head prefill"):
        read_layout(tmp_path, manifest)


@pytest.fixture
def blocks_manifest(manifest):
    manifest.update(context=2048, cache_block=512)
    for part in manifest["parts"][:-1]:
        for phase in ("prefill", "decode"):
            inputs, outputs = part["inputs"].pop(phase), part["outputs"].pop(phase)
            part[phase] = f"{phase}_2048"
            for size in (512, 1024, 1536, 2048):
                name = f"{phase}_{size}"
                part["inputs"][name] = deepcopy(inputs)
                part["inputs"][name][-1]["shape"][-1] = size
                part["outputs"][name] = deepcopy(outputs)
    return manifest


def test_segmented_manifest(blocks_manifest, tmp_path):
    blocks_manifest["parts"][0]["state_factory"] = "init_state"
    layout = read_layout(tmp_path, blocks_manifest)
    assert layout.cache_block == 512
    assert [part.state_factory for part in layout.parts] == [True, False, False]
    for part in layout.parts[:-1]:
        assert [width for width, _ in layout.function_groups(part)] == [
            512,
            1024,
            1536,
            2048,
        ]
        assert part.functions[1].name == "decode_2048"
        assert [pair[0].inputs[-1].shape for pair in part.windows] == [
            (1, 1, 64, 512),
            (1, 1, 64, 1024),
            (1, 1, 64, 1536),
        ]
    assert layout.parts[-1].windows == ()
    assert layout.parts[-1].functions[0].name == "prefill"
    tensors = sum(
        feature.nbytes()
        for part in layout.parts
        for pair in (*part.windows, part.functions)
        for function in pair
        for feature in (*function.inputs, *function.outputs)
    )
    assert layout.workspace() == tensors + layout.context * 4


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("cache_block", None),
        ("cache_block", True),
        ("cache_block", 0),
        ("cache_block", 480),
        ("block", 48),
        ("context", 2047),
        ("context", 17 * 512),
        ("mask", "slice"),
    ],
)
def test_segmented_requires_its_declared_geometry(
    blocks_manifest, tmp_path, key, value
):
    blocks_manifest[key] = value
    with pytest.raises(ValueError, match="cache_block needs aligned cache blocks"):
        read_layout(tmp_path, blocks_manifest)


def test_state_factory_belongs_to_a_block_layer(blocks_manifest, tmp_path):
    blocks_manifest["parts"][-1]["state_factory"] = "init_state"
    with pytest.raises(
        ValueError, match="state_factory must be init_state on a stateful"
    ):
        read_layout(tmp_path, blocks_manifest)
    del blocks_manifest["parts"][-1]["state_factory"]
    blocks_manifest["parts"][0]["state_factory"] = "allocate_cache"
    with pytest.raises(ValueError, match="state_factory must be init_state"):
        read_layout(tmp_path, blocks_manifest)
    del blocks_manifest["cache_block"]
    blocks_manifest["parts"][0]["state_factory"] = "init_state"
    with pytest.raises(
        ValueError, match="state_factory must be init_state on a stateful"
    ):
        read_layout(tmp_path, blocks_manifest)


def test_segmented_rejects_missing_function_and_a_wrong_default(
    blocks_manifest, tmp_path
):
    part = blocks_manifest["parts"][0]
    part["decode"] = "decode_512"
    with pytest.raises(ValueError, match="needs the full-context functions"):
        read_layout(tmp_path, blocks_manifest)
    part["decode"] = "decode_2048"
    del part["inputs"]["decode_512"]
    with pytest.raises(ValueError, match="needs inputs for every cache function"):
        read_layout(tmp_path, blocks_manifest)


def test_segmented_rejects_wrong_mask_or_disconnected_window(blocks_manifest, tmp_path):
    mask = blocks_manifest["parts"][0]["inputs"]["decode_512"][-1]
    mask["shape"][-1] = 2048
    with pytest.raises(ValueError, match="wrong shape for mask in decode_512"):
        read_layout(tmp_path, blocks_manifest)
    mask["shape"][-1] = 512
    blocks_manifest["parts"][1]["inputs"]["decode_512"][0]["shape"][1] = 16
    with pytest.raises(ValueError, match="hidden shape differs.*decode_512"):
        read_layout(tmp_path, blocks_manifest)
