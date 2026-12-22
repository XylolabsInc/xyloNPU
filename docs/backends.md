<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Backends

The suffix of the repo name picks the backend. [Usage](usage.md#modes) explains the mock, simulator and card modes.

Without a downloaded export, `--mock` gives a fixed reply for DX-M1, ARIES and QCS6490. The notes below say what it does with one.

## DEEPX DX-M1

Suffix `-DEEPX`. With the `dxm1` [feature](#native-features), a downloaded export runs on `/dev/dxrt0` through the dense decoder of [dx-open-runtime](https://github.com/XylolabsInc/dx-open-runtime). It uses the options of the model cards: the export's `prefill*/` graphs, fast math and up to six host threads.

| Runs on | Work |
| --- | --- |
| NPU | Attention, MLP and LM-head projections |
| Host | Embeddings, norms, RoPE, attention over the KV cache, activations, projection scaling, token selection |

Some exports also keep a few columns of the MLP output projection on the host (`outlier_k.txt`). If the prefill and decode graphs of a model do not fit on the card together, the runtime swaps them for each request.

The export needs a numeric `pack/dims.txt`; LFM3 layouts and exports with `graphs/resident/` are refused. Context is 2,048 tokens. Prompts use the export's chat template, with reasoning turned off where the template has that switch.

There is no simulator. With a downloaded export, the mock reads the dimensions, graph list and memory plan through dx-open-runtime and runs its token loop over scripted IDs.

## Mobilint ARIES

Suffix `-Mobilint-ARIES`. With the `aries` [feature](#native-features), a downloaded `.mxqpack` runs on the first `/dev/aries*` node through the pack runner of [aries-open-runtime](https://github.com/XylolabsInc/aries-open-runtime), with the same options as `aries-rt pack-llm --chat`.

| Runs on | Work |
| --- | --- |
| NPU | Attention, MLP and LM-head projections |
| Host | Embeddings, norms, RoPE, attention over the KV cache, activations, quantizing inputs and outputs, token selection |

`--sim` runs the same pack on the runtime's CPU simulator. `--mock` drives the loader on a mock device, and the text it prints is filler. Context is 2,048 tokens.

Prompts use the chat prompt that aries-open-runtime has for the model. Granite 4.2, LFM2.5-2.6B and LFM3-1.7B think before they answer, so give them a larger `--max-new`. Packs of base models without a chat template, such as Gemma 4 base and CellGemma, are refused.

## Tenstorrent Tensix

Suffix `-Tenstorrent-Tensix`. xyloNPU starts a [tensix-runner](https://github.com/XylolabsInc/tensix-runner) worker and talks to it over [worker protocol 1](https://github.com/XylolabsInc/tensix-runner/blob/main/docs/worker-protocol.md). There is no mock.

`-tt-model` bundles, including `-Strata-tt-model`, also resolve to this backend. `doctor` compares `bundle_config.json`, `tt_kernel_manifest.json` and `MANIFEST` with each other. The weights are a separate download, and no bundle has run on a card.

`--tensix` takes the worker's settings as one quoted string; the [README](../README.md#quickstart-for-agents) has a full command. The weights directory, `--python`, `--stop` and `--budget` are required.

| Argument | Meaning |
| --- | --- |
| first argument | Absolute path of the weights directory |
| `--python` | Absolute path of the Python that has tensix-runner installed |
| `--stop` | Stop token ID, repeatable |
| `--budget A W K S` | Bytes available on the chip, then bytes for weights, KV cache and workspace |
| `--max-seq` | Context length, a multiple of 32 (default 2048) |
| `--max-new` | Tokens to generate, unless `xylo-npu run` sets its own `--max-new` |
| `--device-id` | Chip number (default 0) |
| `--trace`, `--trace-mb` | Traced decode and its trace region (default 64) |
| `--kernels` | A tensix-kernels checkout (default `$TENSIX_KERNELS`); cannot be combined with `--trace` |
| `--passes`, `--think` | Passed to the worker's `load` and `render` requests |
| `--simulator` | Says that the worker's environment uses ttsim. Also pass `--sim` to `xylo-npu` |

Protocol 1 drives one chip and decodes greedily, so sampling options, `--chips` above 1, `--raw`, images and audio are refused. xyloNPU does not lock the chip. Reserve it before you start.

## QCS6490 DragonWing

Suffix `-QC`. Mock only. With a downloaded export, it reads the QNN runner's `manifest.json` and the tokenizer, and follows the runner's generation loop with scripted IDs.

`doctor` also verifies the ONNX contexts, their `.bin` files, the split LM head and `qnn_multipd.py` if the export has one. It never runs that script.

## Native features

The `aries` and `dxm1` features are off by default and need Rust 1.100 or newer. They build against aries-open-runtime v0.2.1 and dx-open-runtime v0.4.0. This runs a small model on the ARIES simulator:

```sh
MATURIN_PEP517_ARGS="--features aries,dxm1" uv pip install --reinstall-package xylo-npu '.[exports]'
xylo-npu fetch Xylolabs/Qwen3.5-0.8B-Mobilint-ARIES
xylo-npu run Xylolabs/Qwen3.5-0.8B-Mobilint-ARIES "What is 2+2?" --sim
```

## Writing a plugin

A plugin registers a factory under the `xylo_npu.backends.v1` entry point group and returns the `Plugin` in [api.py](../python/xylo_npu/api.py). The factory and the session constructor may read metadata only: no weights, no worker, no device. The Rust side is the `Backend` trait in [core/src/lib.rs](../core/src/lib.rs); the crates in [backends/](../backends) implement it.

The session owns the model and the KV cache. Prefill returns the first token ID, and each decode step returns one more. If the runtime has its own token loop, give the session a `generate` method instead (`StreamSession` in the same file). The host renders the chat template, tokenizes, checks limits and writes the text.
