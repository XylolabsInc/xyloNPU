# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

"""The format 1 Core ML export manifest."""

import json
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

from .. import exports

MANIFEST = "ane.json"
TOKENIZER = ("tokenizer.json", "tokenizer_config.json")
TEMPLATE = "chat_template.jinja"
INT32_MAX = 2**31 - 1
# Tensor and aggregate limits also apply to the compiled descriptions in Rust.
MAX_RANK = 8
MAX_DIMENSION = 2**20
MAX_PARTS = 64
MAX_CACHE_BLOCKS = 16  # MAX_FEATURES in the native backend.
MAX_JSON_BYTES = 2**20
MAX_TEXT_BYTES = 128 * 2**20
MAX_TENSOR_BYTES = 2 * 2**30
MAX_FILE_BYTES = 8 * 2**30
MAX_ACCOUNTED_BYTES = 64 * 2**30
INPUT_ROLES = {"ids", "pos", "last", "mask", "write", "cos", "sin", "hidden"}
OUTPUT_ROLES = {"hidden", "token", "logits"}


def string(obj: dict, key: str) -> str:
    value = obj.get(key)
    if not isinstance(value, str) or not value.strip() or "\0" in value:
        raise ValueError(f"ane.json needs a nonempty {key} string")
    return value


def positive(value) -> bool:
    return type(value) is int and 1 <= value <= INT32_MAX


def read_object(root: Path, name: str) -> dict:
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate key {key!r}")
            result[key] = value
        return result

    with exports.artifact(root, name).open("rb") as file:
        if os.fstat(file.fileno()).st_size > MAX_JSON_BYTES:
            raise ValueError(f"{name} exceeds the 1 MiB manifest size limit")
        data = file.read(MAX_JSON_BYTES + 1)
    if len(data) > MAX_JSON_BYTES:
        raise ValueError(f"{name} exceeds the 1 MiB manifest size limit")
    try:
        obj = json.loads(data, object_pairs_hook=unique)
    except (ValueError, RecursionError) as exc:
        raise ValueError(f"invalid {name}: {exc}") from exc
    if not isinstance(obj, dict):
        raise TypeError(f"{name} must contain a JSON object")
    return obj


class Tensor(NamedTuple):
    name: str
    role: str
    dtype: str
    shape: tuple[int, ...]

    def nbytes(self) -> int:
        return math.prod(self.shape) * (4 if self.dtype == "int32" else 2)


def tensors(
    part: dict, key: str, phase: str, function: str
) -> tuple[Tensor, ...] | None:
    if key not in part:
        return None
    values = part[key]
    if isinstance(values, dict):
        values = values.get(function, values.get(phase))
    if not isinstance(values, list) or any(
        not isinstance(item, dict) for item in values
    ):
        raise ValueError(f"ane.json needs a {key} array for {function}")
    roles = INPUT_ROLES if key == "inputs" else OUTPUT_ROLES
    features = []
    for item in values:
        name, role, dtype = (string(item, field) for field in ("name", "role", "dtype"))
        if role not in roles:
            raise ValueError(
                f"ane.json has an unknown {key} role {role!r} for {function}"
            )
        expected = "int32" if role in {"ids", "pos", "token"} else "fp16"
        dtype = "fp16" if dtype.lower() == "float16" else dtype.lower()
        if dtype != expected:
            raise ValueError(
                f"ane.json needs {expected} for the {role} role in {function}"
            )
        shape = item.get("shape")
        if (
            not isinstance(shape, list)
            or not 1 <= len(shape) <= MAX_RANK
            or not all(positive(n) and n <= MAX_DIMENSION for n in shape)
        ):
            raise ValueError(f"ane.json has an invalid shape for {name} in {function}")
        tensor = Tensor(name, role, dtype, tuple(shape))
        if tensor.nbytes() > MAX_TENSOR_BYTES:
            raise ValueError(f"ane.json tensor {name} in {function} exceeds 2 GiB")
        features.append(tensor)
    if len({spec.role for spec in features}) != len(features) or len(
        {spec.name for spec in features}
    ) != len(features):
        raise ValueError(f"ane.json has duplicate {key} names or roles in {function}")
    return tuple(features)


class Function(NamedTuple):
    name: str
    inputs: tuple[Tensor, ...] | None
    outputs: tuple[Tensor, ...] | None


@dataclass(frozen=True)
class Part:
    package: str
    input: str
    output: str
    functions: tuple[Function, Function]
    state: bool = True
    windows: tuple[tuple[Function, Function], ...] = ()
    state_factory: bool = False


def function_pair(part: dict, names: tuple[str, str]) -> tuple[Function, Function]:
    prefill, decode = (
        Function(
            name,
            tensors(part, "inputs", phase, name),
            tensors(part, "outputs", phase, name),
        )
        for phase, name in zip(("prefill", "decode"), names, strict=True)
    )
    return prefill, decode


def file_table(raw) -> exports.Digests:
    if isinstance(raw, dict):
        items = raw.items()
    elif isinstance(raw, list) and all(isinstance(item, dict) for item in raw):
        items = ((item.get("path"), item) for item in raw)
    else:
        raise ValueError("ane.json needs a files table")
    files = {}
    for key, item in items:
        path = exports.relative(key)
        if path == MANIFEST or path in files:
            raise ValueError(
                f"ane.json has an invalid or duplicate checksum path {path}"
            )
        if not isinstance(item, dict):
            raise TypeError(f"ane.json needs size and sha256 for {path}")
        size, digest = item.get("size"), item.get("sha256")
        limit = (
            MAX_JSON_BYTES
            if path.endswith("/Manifest.json") or path == TEMPLATE
            else MAX_TEXT_BYTES
            if path in TOKENIZER
            else MAX_FILE_BYTES
        )
        if type(size) is not int or not 0 <= size <= limit:
            raise ValueError(f"invalid size for {path} in ane.json")
        if (
            not isinstance(digest, str)
            or re.fullmatch(r"[a-fA-F0-9]{64}", digest) is None
        ):
            raise ValueError(f"invalid SHA-256 for {path} in ane.json")
        files[path] = (digest.lower(), size)
    return files


@dataclass(frozen=True)
class Layout:
    source: str
    revision: str
    parts: tuple[Part, ...]
    context: int
    block: int
    eos: tuple[int, ...]
    files: exports.Digests
    mask: str
    rope: tuple[float, int] | None
    partial_prefill: bool = False
    cache_block: int | None = None

    @classmethod
    def read(cls, root: Path) -> Layout:
        if not (root / MANIFEST).is_file():
            raise ValueError(
                "This -CoreML export needs ane.json for a stateful causal language model."
            )
        manifest = read_object(root, MANIFEST)
        if manifest.get("kind") != "causal-lm":
            raise ValueError(
                "This -CoreML export is not a causal language model (ane.json kind must be causal-lm)."
            )
        if type(manifest.get("format")) is not int or manifest["format"] != 1:
            raise ValueError("ane.json needs format 1")
        if manifest.get("state") is not True:
            raise ValueError("ane.json needs state: true for the Core ML KV cache")
        context, block = manifest.get("context"), manifest.get("block")
        if not positive(context) or not positive(block):
            raise ValueError("ane.json needs positive Int32 context and block sizes")
        if block > context:
            raise ValueError("ane.json block exceeds context")
        eos = manifest.get("eos")
        if not isinstance(eos, list) or any(
            type(t) is not int or not 0 <= t <= INT32_MAX for t in eos
        ):
            raise ValueError(
                "ane.json eos must be a list of nonnegative Int32 token IDs"
            )
        match manifest.get("mask", manifest.get("mask_mode", "through")):
            case "before" | "slice":
                mask = "before"
            case "through" | "write":
                mask = "through"
            case _:
                raise ValueError("ane.json mask mode must be before or through")
        partial_prefill = manifest.get("partial_prefill", False)
        if type(partial_prefill) is not bool:
            raise ValueError("ane.json partial_prefill must be true or false")
        if "prefill_selection" in manifest:
            if manifest["prefill_selection"] != "head_weighted":
                raise ValueError("ane.json has an unsupported prefill_selection")
            if not partial_prefill:
                raise ValueError("ane.json head_weighted needs partial_prefill: true")
        elif partial_prefill:
            raise ValueError(
                "ane.json partial_prefill needs prefill_selection: head_weighted. "
                "The integer last input is unsupported."
            )
        if partial_prefill and (mask != "before" or context + block - 1 > INT32_MAX):
            raise ValueError(
                "ane.json partial_prefill needs a before mask and an Int32 physical cache size"
            )
        cache_block = manifest.get("cache_block")
        if "cache_block" in manifest and (
            not positive(cache_block)
            or cache_block % block
            or context % cache_block
            or context // cache_block > MAX_CACHE_BLOCKS
            or not partial_prefill
            or manifest.get("mask") != "before"
        ):
            raise ValueError(
                "ane.json cache_block needs aligned cache blocks, weighted prefill, and a before mask"
            )
        if (
            context + (block - 1 if partial_prefill and cache_block is None else 0)
            > MAX_DIMENSION
        ):
            raise ValueError("ane.json exceeds the maximum Core ML cache dimension")
        files = file_table(manifest.get("files"))
        for name in TOKENIZER:
            if name not in files:
                raise ValueError(f"{name} is not listed in ane.json")

        entries = manifest.get("parts")
        if (
            not isinstance(entries, list)
            or not 1 <= len(entries) <= MAX_PARTS
            or any(not isinstance(p, dict) for p in entries)
        ):
            raise ValueError(
                "ane.json needs a nonempty parts array of at most 64 parts"
            )
        parts = []
        for entry in entries:
            package = exports.relative(string(entry, "package"))
            if (
                Path(package).suffix != ".mlpackage"
                or f"{package}/Manifest.json" not in files
            ):
                raise ValueError(
                    f"ane.json needs a .mlpackage and its Manifest.json for {package}"
                )
            prefill, decode = (string(entry, phase) for phase in ("prefill", "decode"))
            state = entry.get("state", True)
            if type(state) is not bool:
                raise ValueError(f"ane.json needs true or false as state of {package}")
            state_factory = "state_factory" in entry
            if state_factory and (
                cache_block is None
                or not state
                or entry["state_factory"] != "init_state"
            ):
                raise ValueError(
                    "ane.json state_factory must be init_state on a stateful cache-block part"
                )
            windows = ()
            if cache_block is not None and state:
                if (prefill, decode) != (f"prefill_{context}", f"decode_{context}"):
                    raise ValueError(
                        f"ane.json needs the full-context functions for {package}"
                    )
                expected = {
                    f"{phase}_{width}"
                    for width in range(cache_block, context + 1, cache_block)
                    for phase in ("prefill", "decode")
                }
                for key in ("inputs", "outputs"):
                    if (
                        not isinstance(entry.get(key), dict)
                        or set(entry[key]) != expected
                    ):
                        raise ValueError(
                            f"ane.json needs {key} for every cache function in {package}"
                        )
                windows = tuple(
                    function_pair(entry, (f"prefill_{width}", f"decode_{width}"))
                    for width in range(cache_block, context, cache_block)
                )
            parts.append(
                Part(
                    package,
                    string(entry, "input"),
                    string(entry, "output"),
                    function_pair(entry, (prefill, decode)),
                    state,
                    windows,
                    state_factory,
                )
            )

        rope = None
        if any(
            t.role in ("cos", "sin")
            for p in parts
            for pair in (*p.windows, p.functions)
            for f in pair
            for t in f.inputs or ()
        ):
            theta, dim = (
                manifest.get("rope_theta"),
                manifest.get("head_dim", manifest.get("head_size")),
            )
            if (
                type(theta) not in (int, float)
                or not 0 < theta < math.inf
                or not positive(dim)
                or dim > MAX_DIMENSION
                or dim % 2
            ):
                raise ValueError(
                    "ane.json needs rope_theta and an even head_dim for cos and sin"
                )
            # The last inverse frequency is the largest when theta is below one.
            try:
                peak = float(theta) ** (2 / dim - 1) if theta < 1 else 1.0
            except OverflowError:
                peak = math.inf
            if not math.isfinite(peak * context):
                raise ValueError("ane.json RoPE frequencies or angles are not finite")
            rope = (float(theta), dim)
        layout = cls(
            string(manifest, "source"),
            string(manifest, "revision"),
            tuple(parts),
            context,
            block,
            tuple(eos),
            files,
            mask,
            rope,
            partial_prefill,
            cache_block,
        )
        layout.check_parts()
        if (
            sum(size for _, size in files.values()) + layout.workspace()
            > MAX_ACCOUNTED_BYTES
        ):
            raise ValueError("ane.json exceeds the 64 GiB aggregate budget")
        return layout

    def function_groups(self, part: Part):
        if self.cache_block is not None and part.state:
            yield from zip(
                range(self.cache_block, self.context, self.cache_block),
                part.windows,
                strict=True,
            )
        yield self.context, part.functions

    def check_parts(self) -> None:
        if not any(part.state for part in self.parts):
            raise ValueError(
                "ane.json needs a part with state for the Core ML KV cache"
            )
        if self.partial_prefill and (
            len(self.parts) < 2
            or self.parts[-1].state
            or not all(part.state for part in self.parts[:-1])
        ):
            raise ValueError(
                "ane.json partial_prefill needs stateful layers followed by a stateless head"
            )
        for index, part in enumerate(self.parts):
            main = "ids" if index == 0 else "hidden"
            last = index == len(self.parts) - 1
            calls = (
                (cache, phase, function, width)
                for cache, pair in self.function_groups(part)
                for phase, function, width in zip(
                    ("prefill", "decode"), pair, (self.block, 1), strict=True
                )
            )
            for cache, phase, function, width in calls:
                features = {t.role: t for t in function.inputs or ()}
                weighted_head = self.partial_prefill and last and phase == "prefill"
                if ("last" in features) != weighted_head:
                    raise ValueError(
                        "ane.json last input belongs to the head prefill with partial_prefill"
                    )
                stateless_inputs = {"hidden", "last"} if weighted_head else {"hidden"}
                if self.partial_prefill:
                    wanted = {main, "pos", "mask"} if part.state else stateless_inputs
                    if set(features) != wanted or function.outputs is None:
                        raise ValueError(
                            f"ane.json partial_prefill needs explicit inputs and outputs for {function.name}"
                        )
                if not part.state and set(features) != stateless_inputs:
                    raise ValueError(
                        f"ane.json part {part.package} has no state, so {function.name} needs hidden as its only input"
                    )
                if function.inputs is None:
                    if part.input in ("pos", "mask") or (
                        index == 0 and part.input != "ids"
                    ):
                        raise ValueError(
                            "ane.json needs explicit input roles for these names"
                        )
                elif (
                    main not in features
                    or features[main].name != part.input
                    or ("hidden" if index == 0 else "ids") in features
                ):
                    raise ValueError(
                        f"ane.json needs a single {main} input matching {part.input} in {function.name}"
                    )

                shapes = {
                    "ids": (1, width),
                    "pos": (1,),
                    "last": (1, 1, 1, width),
                    "mask": (1, 1, width, cache),
                    "write": (1, 1, cache, width),
                }
                for t in features.values():
                    if t.role in shapes and t.shape != shapes[t.role]:
                        raise ValueError(
                            f"ane.json has the wrong shape for {t.role} in {function.name}"
                        )
                    if self.partial_prefill and t.role == "hidden":
                        check_hidden_width(t, width, function.name)
                    if t.role in ("cos", "sin"):
                        dim = self.rope[1]
                        if (
                            len(t.shape) < 2
                            or any(n != 1 for n in t.shape[:-2])
                            or t.shape[-2] != width
                            or t.shape[-1] not in (dim // 2, dim)
                        ):
                            raise ValueError(
                                f"ane.json has the wrong RoPE shape for {t.role} in {function.name}"
                            )

                if last and phase == "prefill" and not self.partial_prefill:
                    continue
                if function.outputs is None:
                    if last and part.output != "token":
                        raise ValueError(
                            "ane.json needs an explicit output role for logits-only decode"
                        )
                    continue
                outputs = {t.role: t for t in function.outputs}
                selected = (
                    (outputs.get("token") or outputs.get("logits"))
                    if last
                    else outputs.get("hidden")
                )
                if selected is None or selected.name != part.output:
                    raise ValueError(
                        f"ane.json output roles do not match {part.output} in {function.name}"
                    )
                if self.partial_prefill and not last:
                    check_hidden_width(selected, width, function.name)
                if "token" in outputs and outputs["token"].shape != (1,):
                    raise ValueError("ane.json needs shape [1] for token")
                if (
                    last
                    and "logits" in outputs
                    and any(n != 1 for n in outputs["logits"].shape[:-1])
                ):
                    raise ValueError("ane.json needs one row of decode logits")

        for producer, consumer in zip(self.parts[:-1], self.parts[1:], strict=True):
            consumers = dict(self.function_groups(consumer))
            for width, pair in self.function_groups(producer):
                for output, input_ in zip(
                    pair, consumers.get(width, consumer.functions), strict=True
                ):
                    if output.outputs is not None and input_.inputs is not None:
                        sent = next(t for t in output.outputs if t.role == "hidden")
                        received = next(t for t in input_.inputs if t.role == "hidden")
                        if sent.shape != received.shape:
                            raise ValueError(
                                f"ane.json hidden shape differs between {producer.package} and {consumer.package} in {output.name}"
                            )

    def cpu_argmax(self) -> bool:
        last = self.parts[-1].functions[1].outputs
        return last is not None and not any(t.role == "token" for t in last)

    def package_files(self, package: str) -> tuple[str, ...]:
        return tuple(
            sorted(name for name in self.files if name.startswith(package + "/"))
        )

    def weights(self) -> int:
        names = {
            name for part in self.parts for name in self.package_files(part.package)
        }
        return sum(self.files[name][1] for name in names)

    def workspace(self) -> int:
        """Estimate tensor workspaces for every function the session can load."""
        total = self.context * 4  # Space for the longest reply's selected IDs.
        if self.rope:
            total += self.rope[1] // 2 * 8
        for part in self.parts:
            for cache, pair in self.function_groups(part):
                for function, width in zip(pair, (self.block, 1), strict=True):
                    if function.inputs is None:
                        if width * cache * 2 > MAX_TENSOR_BYTES:
                            raise ValueError("ane.json implicit mask exceeds 2 GiB")
                        total += width * (4 + 2 * cache) + 4
                    else:
                        total += sum(t.nbytes() for t in function.inputs)
                    total += sum(t.nbytes() for t in function.outputs or ())
        return total


def check_hidden_width(tensor: Tensor, width: int, function: str) -> None:
    shape = tensor.shape
    if len(shape) != 4 or (shape[0], shape[2], shape[3]) != (1, 1, width):
        raise ValueError(f"ane.json has the wrong hidden shape in {function}")
