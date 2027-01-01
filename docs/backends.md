<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Backends

Does not support Mobilint NPUs.

The suffix of the repo name picks the backend. [Usage](usage.md#modes) explains the mock, simulator and card modes.

Without a downloaded export, `--mock` gives a fixed reply for DX-M1, NPU40, QCS6490 and Apple Neural Engine. The notes below say what it does with one.

## DEEPX DX-M1

Suffix `-DEEPX`. With the `dxm1` [feature](#native-features), a downloaded export runs on `/dev/dxrt0` through the dense decoder in [xylo-npu-runtime](https://github.com/XylolabsInc/xylo-npu-runtime). xyloNPU uses batched prefill graphs from `prefill*/` or `graphs/` when available. It uses fast math and caps host threads at six, as in the [Qwen3-0.6B-DEEPX example](https://huggingface.co/Xylolabs/Qwen3-0.6B-DEEPX).

| Runs on | Work |
| --- | --- |
| NPU | Attention, MLP and LM-head projections |
| Host | Embeddings, norms, RoPE, attention over the KV cache, activations, projection scaling, token selection |

Some exports also keep a few columns of the MLP output projection on the host (`outlier_k.txt`). If the prefill and decode graphs of a model do not fit on the card together, the runtime swaps them for each request.

The dense decoder reads numeric dimensions from `pack/dims.txt`. LFM3 packs need the runtime's separate LFM3 decoder, which xyloNPU does not use. Card mode rejects the resident decoder layout identified by `graphs/resident/resident.txt`. xyloNPU requests a 2,048-token context. Prompts use the export's chat template, with reasoning turned off where the template has that switch.

There is no simulator. With a downloaded export, `--mock` reads the dimensions, graph list and memory plan through dx-open-runtime and runs its token loop over scripted IDs.

## NPU40

Suffix `-NPU40`. With the `npu40` [feature](#native-features), a downloaded `.n40pack` runs on the first available PCIe NPU card through the pack runner in [xylo-npu-runtime](https://github.com/XylolabsInc/xylo-npu-runtime), with chat formatting as in `npu40-rt pack-llm --chat`.

| Runs on | Work |
| --- | --- |
| NPU | Attention, MLP and LM-head projections |
| Host | Embeddings, norms, RoPE, attention over the KV cache, activations, quantizing inputs and outputs, token selection |

`--sim` runs the pack on the runtime's CPU simulator. `--mock` uses the runtime's in-memory device, and the text it prints is filler. xyloNPU requests a 2,048-token context in both modes and on a card.

The pack runner formats a single user turn with a supported chat template. It may use the model family's general template. A pack needs a usable chat template to generate a reply; packs without one, such as the Gemma 4 base models, are refused. Some models, such as Granite 4.2 and LFM3-1.7B, think before they answer; give them a larger `--max-new`.

## Tenstorrent Tensix

Suffix `-Tenstorrent-Tensix`. xyloNPU starts a [tensix-runner](https://github.com/XylolabsInc/tensix-runner) worker and talks to it over [worker protocol 1](https://github.com/XylolabsInc/tensix-runner/blob/main/docs/worker-protocol.md). There is no mock.

`-tt-model` bundles, including `-Strata-tt-model`, also resolve to this backend. `doctor` compares `bundle_config.json`, `tt_kernel_manifest.json` and `MANIFEST` with each other. The weights are a separate download, and no bundle has run on a card.

`--tensix` takes the worker's settings as one quoted string; the [agent quickstart](agent-quickstart.md) has a full command. The weights directory, `--python`, `--stop` and `--budget` are required.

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

Suffix `-QC`. On the board, install xyloNPU with the `exports` extra and set up the QNN SDK and the export's runner environment. Pass the Python with `onnxruntime-qnn` and the runner's dependencies to `--qc-python`.

```sh
repo=Xylolabs/Qwen3-0.6B-QC
xylo-npu fetch "$repo" --include manifest.json --include MANIFEST --include tokenizer.json \
  --include '*.py' --include '*_ctx*' --include '*.npy' --include '*.npz'
xylo-npu run "$repo" "Hello" --qc-python /path/to/qnn-env/bin/python
xylo-npu serve --model "$repo" --qc-python /path/to/qnn-env/bin/python
```

The worker uses runner scripts from the selected revision of a `Xylolabs/` Hub cache snapshot. Use `--qc-runner DIR` for a separate local runner source directory. Use `--path` to select the model files or a specific cached snapshot.

The runner formats a single user turn and supplies the decoding defaults and stop IDs. The standard `run_qnn_llm.py` also accepts a leading system turn. The worker returns token IDs after generation, and `serve` keeps the model loaded between requests.

PaddleOCR-VL and Granite Docling take one image. An empty prompt uses the runner's OCR or DocLang prompt. Qwen3-VL, LFM2.5-VL, MiniCPM-V, Unlimited-OCR, Molmo3 and LocateAnything also accept an image with a user prompt.

```sh
xylo-npu run Xylolabs/PaddleOCR-VL-1.8-QC 'OCR:' --image page.png \
  --qc-python /path/to/qnn-env/bin/python
```

Pass `image=Path("page.png")` or image bytes to Python's `Runtime.chat`. For `serve`, use one user message with `text` and `image_url` content parts. Set `image_url.url` to a base64 data URL such as `data:image/png;base64,...`.

Qwen3-ASR-1.7B, distil-large-v3.5, whisper-large-v3 and whisper-large-v3-turbo transcribe one PCM WAV file using the runner's default language.

```sh
xylo-npu run Xylolabs/Qwen3-ASR-1.7B-QC --audio speech.wav \
  --qc-python /path/to/qnn-env/bin/python
```

In Python, pass `audio=Path("speech.wav")` or WAV bytes to `Runtime.chat` with one empty user message. For `serve`, use one user message with an `input_audio` part. Set `input_audio.format` to `wav` and `input_audio.data` to the base64-encoded file. The JSON body limit is 1 MiB.

`--mock` uses scripted IDs. `doctor` checks the export files without starting the worker.

## Apple Neural Engine

Suffix `-CoreML`. Native inference needs the `ane` Cargo feature, macOS 15 or later, and a Neural Engine in Core ML's device list. A default build can inspect the export and run `--mock` on Linux or macOS. The backend has no simulator.

| Runs on | Work |
| --- | --- |
| Core ML with CPU and Neural Engine | Named prefill and decode functions, the KV cache and greedy token selection |
| Host | Chat template, tokenization, token IDs, causal masks and positions |

Set `XYLO_NPU_ANE_PLAN=1` to print Core ML compute plans on stderr during `run` or `serve`. For each function that loads, the report counts operations by the device Core ML prefers (CPU or Neural Engine) and counts unknown operations separately. It omits constants without a preferred device. If a plan is unavailable, the report gives the reason.

Core ML compiles the function again for its plan and writes another copy of its weights. This can slow startup and use extra disk space on later starts, too.

Format 1 requires `ane.json` with `kind` set to `causal-lm`, `state` set to `true`, and an ordered list of `.mlpackage` parts. Each stateful part shares one Core ML state between its named prefill and decode functions during a reply. A stateless part such as a separate output head declares `state: false` and takes the hidden tensor. A weighted prefill head also takes row weights. The runtime checks each declaration against the compiled functions and checks that their state layouts match. An embedding export such as `bge-m3-CoreML` needs a different backend.

Each function can declare its tensor names, roles, types and shapes in `inputs` and `outputs`. Runtime inputs can be token IDs, positions, causal masks, write matrices and rotary values. Rotary values use `rope_theta` and `head_dim` from the manifest. With `mask` set to `through`, each row opens slots through its own token for a write matrix. With `before`, each row opens only slots before the first position for a slice write. The backend also accepts `write` and `slice` as aliases. Older exports with the standard names use `through` by default.

With `partial_prefill: true` and `prefill_selection: head_weighted`, the backend pads a short final block and the prefill head selects the first token. The layer parts return the full hidden block. The head's FP16 `last` input has shape `[1, 1, 1, block]`, with weight one at the last valid row and zero elsewhere. A head that can receive non-finite padding must mask those rows before weighting. In older exports, decode consumes the tokens after the full prefill blocks, including the last prompt token.

To use a block cache, set `cache_block` in the format 1 manifest. A 2,048-slot export with `cache_block: 512` and `block: 64` has four windows. The prefill width must divide the cache block size, the cache block size must divide the context, and each stateful part can have up to 16 blocks. The manifest uses weighted prefill and `mask: before`. For each window width `N`, the layer part declares `prefill_N` and `decode_N` with their own inputs and outputs. The part's `prefill` and `decode` entries name its full-width functions.

Each layer part has FP16 states `cache_0`, `cache_1`, and so on, each with shape `[2 * layers_in_part, kv_heads, cache_block, head_dim]`. A window reads the prefix of states through its current block and writes only to that block, at a position relative to its start. In every row of the `[1, 1, T, N]` mask, slots before the absolute position are zero and the remaining slots are -10000. The function adds its own causal mask for the new rows. Core ML can read the cache after writing it in the same call, and with `mask: before` attention masks every overwritten slot in the old cache and takes the new keys and values directly from the current rows. A short final prefill writes padding inside its block. Decode starts at the first padded slot and replaces one slot at a time. The output head uses the weighted prefill interface described above.

A layer part can declare `"state_factory": "init_state"`. Its package then includes a weight-free `init_state` function with one Int32 `seed` input of shape `[1]`, one Int32 `state_ready` output of shape `[1]`, and the full set of cache states. A graph can add the first scalar of each state to `seed` after casting it to Int32. The runtime loads this function to call `newState()`. When the field is omitted, the full-width decode function creates the state.

The backend checks the valid prefill hidden rows, all decode hidden values and all returned FP16 logits for finite values. Each reply starts with fresh KV state. Each loaded function retains its latest prediction resources until they are replaced or the model is released. The backend takes the program's Int32 token or uses CPU argmax, which `doctor` reports. It checks IDs against the logits vocabulary and refuses generated and stop IDs missing from the tokenizer.

`doctor` checks manifest limits, declared sizes and SHA-256 digests, and paths in each package's `Manifest.json`. The manifests have a 1 MiB limit each. The file limit is 8 GiB, with 128 MiB for each tokenizer JSON file and 1 MiB for the chat template. Tensors have fixed shapes with rank at most eight, at most 1,048,576 entries per axis and at most 2 GiB each.

If Core ML refuses a cached compiled package during setup, the backend tries once to rebuild that entry from the export. Rebuilding needs write access to the cache.

The preflight budget estimates package bytes and the tensors declared in `ane.json`. It shows zero KV bytes with `state_bytes: null` until Core ML can describe the compiled state. The KV budget counts one state per layer part, including all its cache blocks. For a block cache, the runtime releases its reference to the previous reply's state at the start of the next reply. The workspace budget covers input and output tensors, client output backings, rotary frequencies and reply IDs. For a contiguous cache it also allows up to four retained states per layer part. The sum including package bytes must fit within physical memory and the 64 GiB cap before loading the models or allocating the runtime's buffers and state. Core ML manages compiler memory, internal workspace and storage padding separately.

Packages compile on the first load. The cache lives under `~/Library/Caches/xylo-npu/ane` or `XYLO_NPU_ANE_CACHE` when set. Each architecture and macOS version has a separate directory of entries named for their source package hashes. An entry with an incomplete directory layout is rebuilt.

## Native features

The `npu40` and `dxm1` features are off by default. The `npu40` feature uses xylo-npu-runtime 0.14.0, and the `dxm1` feature uses the DX-M1 code from xylo-npu-runtime v0.7.4, formerly dx-open-runtime. Build with stable Rust. The DX-M1 feature requires Rust 1.100 or newer. A build with the `npu40` feature contains xylo-npu-runtime, which is under Apache-2.0; xyloNPU's own source stays Apache-2.0.

To run an export on the NPU40 CPU simulator, build with the `npu40` feature.

```sh
MATURIN_PEP517_ARGS="--features npu40" uv pip install --reinstall-package xylo-npu '.[exports]'
xylo-npu fetch Xylolabs/Qwen3.5-0.8B-NPU40
xylo-npu run Xylolabs/Qwen3.5-0.8B-NPU40 "What is 2+2?" --sim
```

The `ane` feature is off by default and links Core ML on macOS. See [Mac setup](agent-quickstart.md#mac-setup).

## Writing a plugin

A plugin registers a factory under the `xylo_npu.backends.v1` entry point group and returns the `Plugin` in [api.py](../python/xylo_npu/api.py). The factory and the session constructor may read metadata only: no weights, no worker, no device. The Rust side is the `Backend` trait in [core/src/lib.rs](../core/src/lib.rs); the crates in [backends/](../backends) implement it.

The session owns the model and the KV cache. Prefill returns the first token ID, and each decode step returns one more. If the runtime has its own token loop, implement `StreamSession.generate` from [api.py](../python/xylo_npu/api.py). The host renders the chat template, tokenizes, checks limits and writes the text.
