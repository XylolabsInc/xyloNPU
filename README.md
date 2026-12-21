<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# xyloNPU

Run NPU inference through one Rust scheduler and Python CLI, loopback HTTP server, or `tinygrad` 0.14.0 device backend across Tenstorrent Tensix, Mobilint ARIES, DEEPX DX-M1, and Qualcomm QCS6490 DragonWing.

## Install and run

Clone the repository with Git, a C toolchain, Rust stable, and `uv`. The first build
fetches the pinned Rust dependencies. The mock prompt needs no model download.

```sh
git clone https://github.com/XylolabsInc/xyloNPU.git && cd xyloNPU
work=$(mktemp -d /tmp/xylo-npu.XXXXXX) && export CARGO_TARGET_DIR="$work/target"
uv venv --python 3.14 "$work/venv" && . "$work/venv/bin/activate" && uv pip install .
xylo-npu run fixture/tiny-DEEPX "Hello" --mock
```

Expect `mock dx-m1`. Omit the prompt to read stdin. Use `--max-new 1` to stop after prefill.

## Quickstart for agents

In the activated environment, run these commands in order. They work offline.

```sh
xylo-npu doctor --mock --json
xylo-npu resolve fixture/tiny-Mobilint-ARIES --mock --json
xylo-npu run fixture/tiny-QC "Hello" --mock --json
```

Expect exit 0, device `mock:0` on the ARIES route, and `"text": "mock qcs6490"`
in the reply. With `--json`, success writes one object to stdout. Exit 2 writes
`error.code`, `error.message`, and `error.hint` to stderr. An interrupt exits 130.
A `memory_budget` error includes the byte counts when the plan exceeds capacity.

Use `xylo-npu resolve Xylolabs/hydra-1-flash-Strata-tt-model --catalog --json`
to check a suffix alone. It returns `tensix`. Plain `resolve` also needs an
eligible device and checks its placement, health and memory plan.
`doctor REPO --path DIR` checks a full local export and reports the inventory.
An empty `devices` array means there is no eligible session in that mode.

```python
from xylo_npu import Runtime

runtime = Runtime(mode="mock")
reply = runtime.chat("fixture/tiny-DEEPX", [{"role": "user", "content": "Hello"}])
print(reply.text, reply.finish_reason)
```

## Serve chat completions

```sh
xylo-npu serve --mock --port 8000 --json
```

Wait for the JSON record with the listening URL. In a second terminal, list the
two models or request a stream. The final event is `data: [DONE]`.

```sh
curl http://127.0.0.1:8000/v1/models
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"fixture/tiny-DEEPX","messages":[{"role":"user","content":"Hi"}],"stream":true}'
```

The loopback server accepts one text chat at a time. It supports greedy decoding,
`max_completion_tokens` or `max_tokens`, and optional server-sent events. Pass
`--model namespace/model-DEEPX` to name a different mock fixture. Repeat
`--model` to serve more than one. Bind local files with `--path REPO=PATH`
for each served model. The server checks each route before listening.

## Local exports

Build the optional native adapters with Rust 1.100 or later. This example
downloads an ARIES pack and runs it on the host simulator.

```sh
MATURIN_PEP517_ARGS="--features aries,dxm1" uv pip install --reinstall-package xylo-npu '.[exports]'
xylo-npu fetch Xylolabs/Qwen3.5-0.8B-Mobilint-ARIES
xylo-npu run Xylolabs/Qwen3.5-0.8B-Mobilint-ARIES "What is 2+2?" --sim
```

Only `fetch` downloads files. Other commands read an explicit `--path` or the Hub
cache. Keep the checksum manifest from the same revision as the selected files.

| Export | What to select with `--path` |
| --- | --- |
| ARIES | A directory with one top-level `.mxqpack`, or the exact file for a variant. Keep `MANIFEST` at the export root. |
| DEEPX | The root containing `MANIFEST.json`, `pack/` and `graphs/`. The native mock needs numeric `dims.txt` and the tokenizer. Use `doctor` to check a single `.dxnn` file or a graph set. |
| Tensix | A packed variant such as `bfp4-packed/`, or a directory with a `manifest.json` file list and SHA-256 digests. For a manager bundle, `doctor` compares `bundle_config.json` and `tt_kernel_manifest.json` against each other and `MANIFEST`. The weights are a separate download. |
| QC | The root with `MANIFEST` and QNN `manifest.json`. The mock uses tokenizer metadata. A full check verifies each ONNX context, companion `.bin`, split head and listed `qnn_multipd.py`. It never imports that script. |

`--mock` uses scripted IDs or a runtime mock. `--sim` selects a host simulator.
Omit both to request a provisioned device. A placement mismatch fails before loading.

## Backends

| HF suffix | Plugin | `--mock` | `--sim` | Device |
| --- | --- | --- | --- | --- |
| `-DEEPX` | `dx-m1` | Export metadata, decode graph list and memory plan from [dx-open-runtime](https://github.com/XylolabsInc/dx-open-runtime), then its prompt driver over scripted IDs | None in the runtime | Not offered |
| `-Mobilint-ARIES` | `aries` | The [ARIES runtime](https://github.com/XylolabsInc/aries-open-runtime) `PackLlmRunner` on its mock device | The same runner on CpuSim | Not offered |
| `-Tenstorrent-Tensix`, `-tt-model` (including `-Strata-tt-model`) | `tensix` | None | A worker on ttsim | [Tensix Runner protocol 1](https://github.com/XylolabsInc/tensix-runner/blob/main/docs/worker-protocol.md) subprocess |
| `-QC` | `qcs6490` | The QNN runner's `manifest.json` layout and generation loop, with scripted IDs | None | Not offered |

Without a local export, `--mock` serves fixed replies for the DX-M1, ARIES and QCS6490
suffixes. The DX-M1 and ARIES device paths stay off until every model operation runs on
the accelerator.

The Tensix adapter needs a separate, reserved worker and the selected weights
directory. A manager bundle alone supplies metadata. Install `.[tensix]` and set
the four shell variables below to your preflighted byte counts.

```sh
xylo-npu run org/Qwen3-4B-Tenstorrent-Tensix "Hello" --tensix \
  "/exports/Qwen3-4B/bfp4 --python /opt/tt/bin/python --stop 151645 \
   --budget $AVAILABLE $WEIGHTS $KV $WORKSPACE --max-seq 4096 --device-id 1"
```

It maps `--max-seq`, `--device-id`, `--trace`, `--trace-mb`, `--kernels`, `--passes` and
`--think` onto the worker's `load` and `render` requests. It refuses sampling options,
`--chips` above 1, `--raw` and media inputs, which protocol 1 cannot carry. The caller
holds the chip lock. For ttsim, pass `--sim` to xylo-npu and `--simulator`
inside the `--tensix` argument.

Plugins register a metadata-only factory in `xylo_npu.backends.v1`.
See [the Python interface](python/xylo_npu/api.py) and [the Rust trait](core/src/lib.rs).
The ARIES and DX-M1 crates in [backends/](backends) implement that trait directly.
The session owns the model and KV cache. Prefill returns the first selected ID.
Each decode step returns one more. The host renders chat messages, tokenizes,
checks limits, and writes the reply.

## tinygrad 0.14.0 backends

[tinygrad/](tinygrad/README.md) ships `DEVICE=ARIES` and `DEVICE=DXM1` backends for stock `tinygrad 0.14.0` using the public [aries-open-suite](https://github.com/XylolabsInc/aries-open-suite) and [dx-open-suite](https://github.com/XylolabsInc/dx-open-suite) toolchains with zero upstream patches.

```sh
cd tinygrad
uv pip install '.[test]'
DEVICE=ARIES xylo-run model.py
DEVICE=DXM1 xylo-run model.py
```

## Hardware checks

| Target | Checks | Result |
| --- | --- | --- |
| Mobilint ARIES (MLA100) | `xylo-npu` 8 pure device-only GEMM subgraphs (`M=64` & `M=1`, `host_work_us=0.0`); `tinygrad` `DEVICE=ARIES` 17 pure NPU graphs (`MatMul`, `Linear`, `Conv2d`, `MLP`, `Transformer`, `TinyJit`) | `8/8` and `17/17` bit-exact (`0` mismatches, `cos=1.000000`) vs `CpuSim` |
| DEEPX DX-M1 | `xylo-npu` pure device-only DXNN v9 graph (`4` frames, `0` host NN ops); `tinygrad` `DEVICE=DXM1` 16 pure NPU graphs across all 6 families | `10,240/10,240` and `16/16` bit-exact (`cos=1.000000`) vs `dxcc-sim` |
| Qualcomm QCS6490 DragonWing | Live QNN HTP v68 smoke (`Qwen3-0.6B`, `219 MB` RSS) and layout/budget check on 132 export manifests | `45/45` LLM manifests matched, `87/87` non-LLM rejected |
| Tenstorrent Blackhole | `48/48` pytest suite on published exports and `tensix-runner` protocol-1 wire handshake | Offline suite and handshake passed; live 1-chip smoke pending free chip lock |

## Tests

```sh
uv pip install '.[tensix,exports]' pytest ruff
cargo test --locked --workspace
cargo clippy --locked --workspace --all-targets --all-features -- -D warnings
python -B -m pytest -p no:cacheprovider -W error
ruff check --no-cache .
```

The optional published-export tests use `XYLO_NPU_ARIES_EXPORT`
(`Xylolabs/Qwen3.5-0.8B-Mobilint-ARIES`), `XYLO_NPU_DEEPX_EXPORT`
(`Xylolabs/Qwen3-0.6B-DEEPX`) and `XYLO_NPU_QC_EXPORT`
(`Xylolabs/Llama-3.2-1B-Instruct-QC`). For the Rust CpuSim test, set
`XYLO_NPU_ARIES_PACK` to the `.mxqpack` file and run
`cargo test --release -p xylo-npu-aries`.

## License

[Apache-2.0](LICENSE) covers the core, bindings, CLI, and plugins in this directory.
See [NOTICE](NOTICE). Each model and external runtime retains its own license.

## Trademarks

Independent community projects; not affiliated with, endorsed by, or sponsored by Tenstorrent Inc., DEEPX Co., Ltd., Mobilint, Inc., or Qualcomm Incorporated. Tenstorrent, Tensix, Blackhole, Wormhole, DEEPX, DX-M1, Mobilint, ARIES, Qualcomm, Dragonwing, and Hexagon are trademarks or registered trademarks of their respective owners.
