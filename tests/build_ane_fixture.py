# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

"""Build small ML Programs with seeded random weights, using coremltools 9.0.

Both keep state in the stock fixture. With --stateless-head the second part takes
only hidden and has no state. With --weighted the stateless prefill adds FP16 row
weights, and the first part returns infinity in hidden for token ID 0.
With --blocks, each layer part shares its four 8-slot cache blocks across its functions.
With --contiguous, the same layers use one cache and the same weighted head.

Run in a separate Python 3.13 environment. The resulting export needs only Core ML.
"""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import coremltools as ct
import numpy as np
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import Function, Program, types

CONTEXT, BLOCK, WIDTH = 32, 4, 256
CACHE_BLOCK = 8
WORDS = "abcdefghijklmnop"
VOCAB = 2 + len(WORDS)


def visible(mask):
    return mb.reduce_sum(x=mb.cast(x=mb.equal(x=mask, y=np.float16(0)), dtype="fp16"))


def choose(hidden, length, weights, extra=None, fault=None):
    last = mb.slice_by_index(x=hidden, begin=[0, length - 1, 0], end=[1, length, WIDTH])
    last = mb.reshape(x=last, shape=[1, WIDTH])
    signal = mb.slice_by_index(x=last, begin=[0, 0], end=[1, 1])
    if extra is not None:
        signal = mb.add(x=signal, y=extra)
    winner = mb.mod(x=mb.cast(x=signal, dtype="int32"), y=len(WORDS))
    winner = mb.cast(x=mb.add(x=winner, y=2), dtype="fp16")
    delta = mb.sub(x=np.arange(VOCAB, dtype=np.float16), y=winner)
    bias = mb.mul(x=mb.square(x=delta), y=np.float16(-1))
    noise = mb.linear(x=last, weight=weights)
    noise = mb.slice_by_index(x=noise, begin=[0, 0], end=[1, VOCAB])
    if fault is not None:
        normal = mb.add(x=bias, y=noise)
        if fault == "bad-token":
            winner = mb.reduce_argmax(x=normal, axis=1)
            token = mb.add(x=winner, y=np.int32(VOCAB), name="token")
            return token, mb.identity(x=normal, name="logits")
        token = mb.reduce_argmax(x=normal, axis=1, name="token")
        zero = mb.cast(x=mb.greater(x=normal, y=np.float16(1000)), dtype="fp16")
        if fault == "decode-nan":
            nan = mb.real_div(x=zero, y=zero)
            logits = mb.select(
                cond=np.arange(VOCAB) == VOCAB - 1, a=nan, b=normal, name="logits"
            )
        else:
            logits = mb.real_div(x=normal, y=zero, name="logits")
        return token, logits
    logits = mb.add(x=bias, y=noise, name="logits")
    return mb.reduce_argmax(x=logits, axis=1, name="token"), logits


def advance(kv, delta):
    old = mb.read_state(input=kv)
    first = mb.slice_by_index(x=old, begin=[0, 0, 0, 0], end=[1, 1, 1, 1])
    total = mb.add(x=first, y=delta)
    mb.coreml_update_state(state=kv, value=mb.tile(x=total, reps=[1, 1, CONTEXT, 4]))
    return mb.reshape(x=total, shape=[1])


def program(part, length, weights, head, fault):
    ids = mb.TensorSpec((1, length), types.int32)
    hidden = mb.TensorSpec((1, length, WIDTH), types.fp16)
    pos = mb.TensorSpec((1,), types.int32)
    mask = mb.TensorSpec((1, 1, length, CONTEXT), types.fp16)
    state = mb.StateTensorSpec((1, 1, CONTEXT, 4), types.fp16)
    target = ct.target.macOS15

    if part == 0:

        @mb.program(input_specs=[ids, pos, mask, state], opset_version=target)
        def model(ids, pos, mask, kv):
            ids = mb.cast(x=ids, dtype="fp16")
            total = advance(kv, mb.reduce_sum(x=ids))
            marker = mb.add(x=total, y=mb.cast(x=pos, dtype="fp16"))
            marker = mb.add(x=marker, y=visible(mask))
            ids = mb.expand_dims(x=ids, axes=[-1])
            signal = mb.add(x=marker, y=ids)
            if head:
                # 0 for every known word (its ID is at least 2), infinite for ID 0.
                unknown = mb.floor(x=mb.real_div(x=np.float16(1), y=ids))
                signal = mb.add(x=signal, y=unknown)
            random_features = mb.linear(
                x=mb.tile(x=ids, reps=[1, 1, WIDTH]), weight=weights
            )
            return mb.concat(
                values=[signal, random_features], axis=-1, name="hidden_out"
            )
    elif head:

        @mb.program(input_specs=[hidden], opset_version=target)
        def model(hidden_in):
            return choose(hidden_in, length, weights, fault=fault)
    else:

        @mb.program(input_specs=[hidden, pos, mask, state], opset_version=target)
        def model(hidden_in, pos, mask, kv):
            count = advance(kv, np.float16(length))
            extra = mb.add(x=mb.cast(x=pos, dtype="fp16"), y=visible(mask))
            return choose(hidden_in, length, weights, mb.add(x=extra, y=count), fault)

    outputs = (
        [ct.TensorType(name="hidden_out", dtype=np.float16)]
        if part == 0
        else [
            ct.TensorType(name="token", dtype=np.int32),
            ct.TensorType(name="logits", dtype=np.float16),
        ]
    )
    return ct.convert(
        model, minimum_deployment_target=target, outputs=outputs, skip_model_load=True
    )


def padded_program(part, length, weights, fault):
    target = ct.target.macOS15
    if part == 1:
        hidden = mb.TensorSpec((1, WIDTH, 1, length), types.fp16)

        def head(row):
            return choose(
                mb.reshape(x=row, shape=[1, 1, WIDTH]), 1, weights, fault=fault
            )

        if length == BLOCK:
            last = mb.TensorSpec((1, 1, 1, BLOCK), types.fp16)

            @mb.program(input_specs=[hidden, last], opset_version=target)
            def model(hidden_in, last):
                safe = mb.select(
                    cond=mb.greater(x=last, y=np.float16(0)),
                    a=hidden_in,
                    b=np.float16(0),
                )
                return head(
                    mb.reduce_sum(x=mb.mul(x=safe, y=last), axes=[3], keep_dims=True)
                )

        else:

            @mb.program(input_specs=[hidden], opset_version=target)
            def model(hidden_in):
                return head(hidden_in)

        outputs = [
            ct.TensorType(name="token", dtype=np.int32),
            ct.TensorType(name="logits", dtype=np.float16),
        ]
    else:
        ids = mb.TensorSpec((1, length), types.int32)
        pos = mb.TensorSpec((1,), types.int32)
        mask = mb.TensorSpec((1, 1, length, CONTEXT), types.fp16)
        cache = mb.StateTensorSpec((1, 1, CONTEXT + BLOCK - 1, 4), types.fp16)

        @mb.program(input_specs=[ids, pos, mask, cache], opset_version=target)
        def model(ids, pos, mask, cache):
            values = mb.cast(x=ids, dtype="fp16")
            ids = mb.expand_dims(x=values, axes=[-1])
            seen = mb.real_div(x=visible(mask), y=np.float16(length))
            signal = mb.add(x=ids, y=seen)
            signal = mb.add(x=signal, y=mb.floor(x=mb.real_div(x=np.float16(1), y=ids)))
            features = mb.linear(x=mb.tile(x=ids, reps=[1, 1, WIDTH]), weight=weights)
            hidden = mb.concat(values=[signal, features], axis=-1)
            hidden = mb.expand_dims(
                x=mb.transpose(x=hidden, perm=[0, 2, 1]), axes=[2], name="hidden_out"
            )
            old = mb.read_state(input=cache)
            updates = mb.tile(
                x=mb.reshape(x=values, shape=[1, 1, length, 1]), reps=[1, 1, 1, 4]
            )
            begin = mb.concat(values=[[0], [0], pos, [0]], axis=0)
            end = mb.concat(
                values=[[0], [0], mb.add(x=pos, y=np.int32(length)), [0]], axis=0
            )
            filled = mb.slice_update(
                x=old,
                update=updates,
                begin=begin,
                end=end,
                begin_mask=[True, True, False, True],
                end_mask=[True, True, False, True],
            )
            mb.coreml_update_state(state=cache, value=filled)
            return hidden

        outputs = [ct.TensorType(name="hidden_out", dtype=np.float16)]
    return ct.convert(
        model, minimum_deployment_target=target, outputs=outputs, skip_model_load=True
    )


FAULTS = ("prefill-inf", "padded-prefill-inf", "decode-nan", "wrong-state", "bad-token")
BLOCK_FAULTS = ("wrong-block-state", "wrong-factory-state", "missing-block-function")


def cache_states(window, segmented):
    if segmented:
        return {
            f"cache_{i}": mb.state_tensor_placeholder(
                (2, 1, CACHE_BLOCK, 4), dtype=types.fp16
            )
            for i in range(window // CACHE_BLOCK)
        }
    return {
        "cache": mb.state_tensor_placeholder(
            (2, 1, CONTEXT + BLOCK - 1, 4), dtype=types.fp16
        )
    }


def layer_body(main, pos, mask, states, weights, part, length, window, segmented):
    if part == 0:
        fresh = mb.cast(x=main, dtype="fp16")
    else:
        first = mb.slice_by_index(x=main, begin=[0, 0, 0, 0], end=[1, 1, 1, length])
        marker = mb.cast(x=mb.reshape(x=first, shape=[1, length]), dtype="int32")
        fresh = mb.cast(x=mb.add(x=mb.mod(x=marker, y=16), y=1), dtype="fp16")

    caches = [mb.read_state(input=state) for state in states]
    slots = CACHE_BLOCK if segmented else window
    rows = [
        mb.reshape(
            x=mb.slice_by_index(x=cache, begin=[0, 0, 0, 0], end=[1, 1, slots, 1]),
            shape=[slots],
        )
        for cache in caches
    ]
    past = rows[0] if len(rows) == 1 else mb.concat(values=rows, axis=0)
    opened = mb.cast(x=mb.equal(x=mask, y=np.float16(0)), dtype="fp16")
    visible_past = mb.reduce_sum(x=mb.mul(x=opened, y=past), axes=[3])
    prefix = mb.matmul(x=fresh, y=np.triu(np.ones((length, length), dtype=np.float16)))
    signal = mb.add(x=mb.reshape(x=visible_past, shape=[1, length]), y=prefix)
    signal = mb.add(x=signal, y=mb.mul(x=fresh, y=np.float16(3)))

    # The slot behind the rows written at the start of a block has never been
    # written in this reply. Make stale state visible even though the attention
    # mask hides it. Core ML may run this read after the write below, so the check
    # must not look at a slot of this call.
    first_slot = mb.equal(x=mb.mod(x=pos, y=CACHE_BLOCK), y=0)
    behind = mb.add(x=pos, y=np.int32(length))
    # Gather still runs away from a block start, where behind can be out of
    # bounds. Use an already written slot for those calls.
    probe = mb.select(cond=first_slot, a=behind, b=np.int32(0))
    occupied = mb.not_equal(x=mb.gather(x=past, indices=probe), y=np.float16(0))
    stale = mb.logical_and(x=first_slot, y=occupied)
    signal = mb.select(cond=stale, a=np.float16(np.inf), b=signal)

    local = mb.sub(x=pos, y=np.int32(window - slots))
    updates = mb.tile(x=mb.reshape(x=fresh, shape=[1, 1, length, 1]), reps=[2, 1, 1, 4])
    filled = mb.slice_update(
        x=caches[-1],
        update=updates,
        begin=mb.concat(values=[[0, 0], local, [0]], axis=0),
        end=mb.concat(
            values=[[0, 0], mb.add(x=local, y=np.int32(length)), [0]], axis=0
        ),
        begin_mask=[True, True, False, True],
        end_mask=[True, True, False, True],
    )
    mb.coreml_update_state(state=states[-1], value=filled)
    features = mb.linear(
        x=mb.tile(x=mb.expand_dims(x=fresh, axes=[-1]), reps=[1, 1, WIDTH]),
        weight=weights,
    )
    hidden = mb.concat(values=[mb.expand_dims(x=signal, axes=[-1]), features], axis=2)
    return mb.expand_dims(
        x=mb.transpose(x=hidden, perm=[0, 2, 1]), axes=[2], name="hidden_out"
    )


def cache_layer(part, weights, segmented, fault):
    program = Program()
    inputs, outputs = {}, {}
    main, role, dtype = (
        ("ids", "ids", "int32") if part == 0 else ("hidden_in", "hidden", "fp16")
    )
    target = ct.target.macOS15
    for window in range(
        CACHE_BLOCK if segmented else CONTEXT, CONTEXT + 1, CACHE_BLOCK
    ):
        for phase, length in (("prefill", BLOCK), ("decode", 1)):
            name = f"{phase}_{window}" if segmented else phase
            hidden = [1, WIDTH, 1, length]
            main_shape = [1, length] if part == 0 else hidden
            mask = [1, 1, length, window]
            inputs[name] = [
                tensor(main, role, dtype, main_shape),
                tensor("pos", "pos", "int32", [1]),
                tensor("mask", "mask", "fp16", mask),
            ]
            outputs[name] = [tensor("hidden_out", "hidden", "fp16", hidden)]
            if fault == "missing-block-function" and part == 1 and name == "decode_16":
                continue
            states = cache_states(window, segmented)
            if fault == "wrong-block-state" and part == 1 and window == 16:
                states["cache_2"] = states.pop("cache_1")
            placeholders = {
                main: mb.placeholder(
                    main_shape, dtype=types.int32 if part == 0 else types.fp16
                ),
                "pos": mb.placeholder((1,), dtype=types.int32),
                "mask": mb.placeholder(mask, dtype=types.fp16),
                **states,
            }
            with Function(placeholders, opset_version=target) as fn:
                fn.set_outputs(
                    [
                        layer_body(
                            fn.inputs[main],
                            fn.inputs["pos"],
                            fn.inputs["mask"],
                            [fn.inputs[state] for state in states],
                            weights,
                            part,
                            length,
                            window,
                            segmented,
                        )
                    ]
                )
            program.add_function(name, fn)

    if segmented:
        width = (
            CONTEXT - CACHE_BLOCK
            if fault == "wrong-factory-state" and part == 1
            else CONTEXT
        )
        states = cache_states(width, True)
        seed = {"seed": mb.placeholder((1,), dtype=types.int32)}
        with Function(seed | states, opset_version=target) as fn:
            status = fn.inputs["seed"]
            # Keep every state live through conversion. The backend only calls newState().
            for name in states:
                state = mb.read_state(input=fn.inputs[name])
                first = mb.slice_by_index(x=state, begin=[0, 0, 0, 0], end=[1, 1, 1, 1])
                status = mb.add(
                    x=status, y=mb.cast(x=mb.reshape(x=first, shape=[1]), dtype="int32")
                )
            fn.set_outputs([mb.identity(x=status, name="state_ready")])
        program.add_function("init_state", fn)
    prefill, decode = (
        (f"prefill_{CONTEXT}", f"decode_{CONTEXT}")
        if segmented
        else ("prefill", "decode")
    )
    program.export_as_multifunction = True
    program.default_function_name = decode
    model = ct.convert(program, minimum_deployment_target=target, skip_model_load=True)
    return model, {
        "prefill": prefill,
        "decode": decode,
        "input": main,
        "output": "hidden_out",
        "inputs": inputs,
        "outputs": outputs,
    }


def build_cache_fixture(directory, segmented, fault):
    directory.mkdir(parents=True)
    rng = np.random.default_rng(926)
    parts = []
    for index in range(2):
        weights = rng.uniform(-0.004, 0.004, (WIDTH - 1, WIDTH)).astype(np.float16)
        model, part = cache_layer(index, weights, segmented, fault)
        package = f"layer{index}.mlpackage"
        model.save(str(directory / package))
        part["package"] = package
        if segmented:
            part["state_factory"] = "init_state"
        parts.append(part)
    with TemporaryDirectory() as staging:
        desc = ct.utils.MultiFunctionDescriptor()
        weights = rng.uniform(-0.0001, 0.0001, (WIDTH, WIDTH)).astype(np.float16)
        for phase, width in (("prefill", BLOCK), ("decode", 1)):
            source = str(Path(staging) / f"{phase}.mlpackage")
            padded_program(1, width, weights, None).save(source)
            desc.add_function(source, "main", phase)
        desc.default_function_name = "decode"
        ct.utils.save_multifunction(desc, str(directory / "head.mlpackage"))
    parts.append(
        {
            "package": "head.mlpackage",
            "prefill": "prefill",
            "decode": "decode",
            "state": False,
            "input": "hidden_in",
            "output": "token",
            "inputs": {
                "prefill": [
                    tensor("hidden_in", "hidden", "fp16", [1, WIDTH, 1, BLOCK]),
                    tensor("last", "last", "fp16", [1, 1, 1, BLOCK]),
                ],
                "decode": [tensor("hidden_in", "hidden", "fp16", [1, WIDTH, 1, 1])],
            },
            "outputs": {
                phase: [
                    tensor("token", "token", "int32", [1]),
                    tensor("logits", "logits", "fp16", [1, VOCAB]),
                ]
                for phase in ("prefill", "decode")
            },
        }
    )
    write_export(
        directory, parts, weighted=True, cache_block=CACHE_BLOCK if segmented else None
    )


def build(directory, head=False, fault=None, weighted=False):
    directory.mkdir(parents=True)
    weighted = weighted or fault == "padded-prefill-inf"
    head = (
        head
        or weighted
        or fault
        in (
            "decode-nan",
            "wrong-state",
            "bad-token",
        )
    )
    rng = np.random.default_rng(926)
    parts = []
    for part, shape, bound in [
        (0, (WIDTH - 1, WIDTH), 0.004),
        (1, (WIDTH, WIDTH), 0.0001),
    ]:
        weights = rng.uniform(-bound, bound, shape).astype(np.float16)
        package = f"part{part}.mlpackage"
        inputs, outputs = {}, {}
        with TemporaryDirectory() as staging:
            desc = ct.utils.MultiFunctionDescriptor()
            for function, length in [("prefill", BLOCK), ("decode", 1)]:
                source = str(Path(staging) / f"{function}.mlpackage")
                phase_fault = (
                    fault
                    if (
                        fault in ("prefill-inf", "padded-prefill-inf")
                        and function == "prefill"
                    )
                    or (fault in ("bad-token", "decode-nan") and function == "decode")
                    else None
                )
                if weighted:
                    padded_program(part, length, weights, phase_fault).save(source)
                else:
                    program(part, length, weights, head, phase_fault).save(source)
                desc.add_function(source, "main", function)
                hidden_shape = [1, WIDTH, 1, length] if weighted else [1, length, WIDTH]
                main = (
                    ("ids", "ids", "int32", [1, length])
                    if part == 0
                    else ("hidden_in", "hidden", "fp16", hidden_shape)
                )
                inputs[function] = [tensor(*main)]
                if part == 0 or not head:
                    inputs[function] += [
                        tensor("pos", "pos", "int32", [1]),
                        tensor("mask", "mask", "fp16", [1, 1, length, CONTEXT]),
                    ]
                if weighted and part == 1 and function == "prefill":
                    inputs[function].append(
                        tensor("last", "last", "fp16", [1, 1, 1, BLOCK])
                    )
                outputs[function] = (
                    [tensor("hidden_out", "hidden", "fp16", hidden_shape)]
                    if part == 0
                    else [
                        tensor("token", "token", "int32", [1]),
                        tensor("logits", "logits", "fp16", [1, VOCAB]),
                    ]
                )
            desc.default_function_name = "decode"
            ct.utils.save_multifunction(desc, str(directory / package))
        parts.append(
            {
                "package": package,
                "prefill": "prefill",
                "decode": "decode",
                "input": "ids" if part == 0 else "hidden_in",
                "output": "hidden_out" if part == 0 else "token",
                "inputs": inputs,
                "outputs": outputs,
            }
            | (
                {"state": False}
                if part == 1 and head and fault != "wrong-state"
                else {}
            )
        )

    write_export(directory, parts, weighted)


def write_export(directory, parts, weighted, cache_block=None):
    vocab = {"[UNK]": 0, "[EOS]": 1, **{word: i for i, word in enumerate(WORDS, 2)}}
    tokenizer = {
        "version": "1.0",
        "added_tokens": [],
        "normalizer": None,
        "pre_tokenizer": {"type": "Whitespace"},
        "post_processor": None,
        "decoder": None,
        "model": {"type": "WordLevel", "vocab": vocab, "unk_token": "[UNK]"},
    }
    (directory / "tokenizer.json").write_text(json.dumps(tokenizer), encoding="utf-8")
    (directory / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "chat_template": "{{ messages[-1]['content'] }}",
                "eos_token": "[EOS]",
            }
        ),
        encoding="utf-8",
    )
    files = {}
    for file in sorted(p for p in directory.rglob("*") if p.is_file()):
        data = file.read_bytes()
        files[file.relative_to(directory).as_posix()] = {
            "size": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
        }
    manifest = {
        "format": 1,
        "kind": "causal-lm",
        "source": "fixture/tiny",
        "revision": "fixture-1",
        "parts": parts,
        "context": CONTEXT,
        "block": BLOCK,
        "state": True,
        "mask": "before" if weighted else "write",
        "eos": [1],
        "files": files,
    }
    if weighted:
        manifest["partial_prefill"] = True
        manifest["prefill_selection"] = "head_weighted"
    if cache_block is not None:
        manifest["cache_block"] = cache_block
    (directory / "ane.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"{len(parts)} packages, {sum(item['size'] for item in files.values())} declared bytes"
    )


def tensor(name, role, dtype, shape):
    return {"name": name, "role": role, "dtype": dtype, "shape": shape}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="new export directory")
    parser.add_argument("--stateless-head", action="store_true")
    parser.add_argument("--weighted", action="store_true")
    caches = parser.add_mutually_exclusive_group()
    caches.add_argument("--blocks", action="store_true")
    caches.add_argument("--contiguous", action="store_true")
    parser.add_argument("--fault", choices=FAULTS + BLOCK_FAULTS)
    args = parser.parse_args()
    if args.blocks or args.contiguous:
        if (args.fault and not (args.blocks and args.fault in BLOCK_FAULTS)) or (
            args.stateless_head or args.weighted
        ):
            parser.error(
                "cache fixtures have a weighted head and only --blocks takes cache faults"
            )
        build_cache_fixture(args.directory, args.blocks, args.fault)
    elif args.fault in BLOCK_FAULTS:
        parser.error("cache faults need --blocks")
    else:
        build(args.directory, args.stateless_head, args.fault, args.weighted)
