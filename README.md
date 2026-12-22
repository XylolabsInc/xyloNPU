<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# xyloNPU

Run NPU inference through one Rust scheduler and Python CLI or loopback HTTP server across Tenstorrent Tensix, Mobilint ARIES, DEEPX DX-M1, and Qualcomm QCS6490 DragonWing.

## How to start with agents

Start Claude Code, Codex, Antigravity or another coding agent in an empty folder and paste this:

```text
Set up https://github.com/XylolabsInc/xyloNPU for me.
1. Read its README.md and AGENTS.md on GitHub first; the quickstart clones the repository itself.
2. Run the prerequisite checks and tell me what is missing before you install anything.
3. Follow "Quickstart (for agents)" in the README with the release it names.
4. Run the smoke test. It should end with:
   mock dx-m1
5. Show me the real output, say whether it matches, and list what you installed and where.
Ask me before you use sudo, install or load a driver, or open a card.
```

Then ask for what you need, for example:

- "Start the chat completions server in mock mode and send it a request with curl."
- "Check a downloaded export with xylo-npu doctor and tell me which backend it needs."

Mock mode needs no device. Only the Tensix route opens hardware, through a tensix-runner worker, and the agent asks before it does that. While cloning a release, git may warn that the tag "is not a commit"; that is harmless. [AGENTS.md](AGENTS.md) has the rules for working on the code.

## Quickstart (for agents)

Last run on Linux x86_64 with Python 3.14.0, Rust 1.100.1 and uv 0.9.8. The mock commands need no device and no model download.

```sh
uname -sm                # Linux x86_64
uv --version             # uv 0.9.8 in the last run
uv python find 3.14      # a CPython 3.14 path (requires-python >=3.14); uv venv downloads one if missing
rustc --version          # rustc 1.85 or newer; 1.100 or newer with --features aries,dxm1
cc --version             # any C compiler and linker for Cargo
df -Pk "${TMPDIR:-/tmp}" | awk 'NR==2 {print ($4 >= 1048576) ? "disk-ok" : "need 1 GiB"}'   # disk-ok
tensix-runner info       # needs the device: Tensix route only, prints the device info
```

Install from the `v0.1.0` tag. `Cargo.lock` pins every Rust crate, maturin builds with `locked = true`, and the package has no Python runtime dependencies.

```sh
git clone --branch v0.1.0 --depth 1 https://github.com/XylolabsInc/xyloNPU.git && cd xyloNPU
work=$(mktemp -d "${TMPDIR:-/tmp}/xylo-npu.XXXXXX") && export CARGO_TARGET_DIR="$work/target"
uv venv --python 3.14 "$work/venv" && . "$work/venv/bin/activate"
uv pip install .
```

Smoke test, offline:

```sh
xylo-npu run fixture/tiny-DEEPX "Hello" --mock     # mock dx-m1
```

Each of these exits 0 and prints one JSON object:

```sh
xylo-npu doctor --mock --json                                            # devices ["mock:0"] for aries, dx-m1, qcs6490; [] for tensix
xylo-npu resolve fixture/tiny-Mobilint-ARIES --mock --json               # "backend": "aries", ... "device": "mock:0"
xylo-npu run fixture/tiny-QC "Hello" --mock --json                       # {"text": "mock qcs6490", "backend": "qcs6490", "finish_reason": "stop", "prompt_tokens": 25, "completion_tokens": 13}
xylo-npu resolve Xylolabs/hydra-1-flash-Strata-tt-model --catalog --json # {"repo": "Xylolabs/hydra-1-flash-Strata-tt-model", "backend": "tensix"}
```

Server check:

```sh
xylo-npu serve --mock --port 8000 --json > "$work/serve.log" 2>&1 & server=$!
until grep -q '"url"' "$work/serve.log" || ! kill -0 $server; do sleep 0.2; done
head -1 "$work/serve.log"    # {"url": "http://127.0.0.1:8000/v1", "mode": "mock"}
curl -s http://127.0.0.1:8000/v1/models | python -c 'import json,sys; print([m["id"] for m in json.load(sys.stdin)["data"]])'
# ['fixture/tiny-DEEPX', 'fixture/tiny-Mobilint-ARIES']
kill $server
```

The same mock from Python prints `mock dx-m1 stop`:

```python
from xylo_npu import Runtime

runtime = Runtime(mode="mock")
reply = runtime.chat("fixture/tiny-DEEPX", [{"role": "user", "content": "Hello"}])
print(reply.text, reply.finish_reason)
```

Needs the device. The DX-M1, ARIES and QCS6490 device paths are not offered yet, so only the Tensix route opens hardware, through a reserved [tensix-runner](https://github.com/XylolabsInc/tensix-runner) worker. Set the four budget variables to your preflighted byte counts ([Backends](#backends) lists the mapped options):

```sh
uv pip install '.[tensix]'
xylo-npu run org/Qwen3-4B-Tenstorrent-Tensix "Hello" --tensix \
  "/exports/Qwen3-4B/bfp4 --python /opt/tt/bin/python --stop 151645 \
   --budget $AVAILABLE $WEIGHTS $KV $WORKSPACE --max-seq 4096 --device-id 1"
```

Common failures:

- `xylo-npu: no available dx-m1 device for fixture/tiny-DEEPX` → add `--mock`. `--sim` works only for ARIES, with the `aries` native feature and a local pack ([Local exports](#local-exports)).
- `xylo-npu: specify a --model with an available device or use --mock` → give `serve` either `--mock` or `--model namespace/model-SUFFIX`.
- `xylo-npu: fetching needs the huggingface_hub package` → `uv pip install '.[exports]'`.
- `xylo-npu: unrecognized export suffix for foo/bar-XYZ` → use a case-sensitive suffix from `xylo-npu doctor --mock --json`.
- `failed to unpack package` ... `File exists (os error 17)` → two Cargo builds unpacked into one `CARGO_HOME` at the same time; rerun `uv pip install .`.
- `error: No interpreter found for Python 3.14` → `uv python install 3.14`, or allow uv to download Python.

Outputs:

- `$work/target`: the Cargo build tree (`CARGO_TARGET_DIR`), about 80 MB for the default build. Crate downloads go to `$CARGO_HOME` (default `~/.cargo`).
- `$work/venv`: the `xylo-npu` script and the `xylo_npu._core` extension module.
- `xylo-npu fetch` writes to the Hugging Face cache (`HF_HOME`, default `~/.cache/huggingface`) or `--local-dir`. Other commands only read it.
- Results go to stdout and errors to stderr. `serve` writes its access log to stderr; nothing else writes logs.

### Slow start (for humans)

xyloNPU picks an NPU backend from the Hugging Face repo suffix and runs generation through one Rust scheduler. You can drive it from the `xylo-npu` CLI, the Python `Runtime` class or a loopback chat completions server. `--mock` runs scripted fixtures, and `--sim` runs a vendor host simulator.

1. `uv venv` creates a Python 3.14 environment in a scratch directory, and `CARGO_TARGET_DIR` keeps the Rust build there too.
2. `uv pip install .` builds the Rust core and its Python bindings with maturin, using the crate versions in `Cargo.lock`.
3. `xylo-npu run fixture/tiny-DEEPX "Hello" --mock` exercises the CLI, the plugin registry and the scheduler without hardware.
4. Continue with [Serve chat completions](#serve-chat-completions), [Local exports](#local-exports) and [Backends](#backends).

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

Build the optional native adapters with Rust 1.100 or later. They compile
aries-open-runtime v0.1.2 and dx-open-runtime v0.1.3. This example downloads an
ARIES pack and runs it on the host simulator.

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

## CLI output and exit codes

With `--json`, success writes one object to stdout. Exit 2 writes `error.code`, `error.message` and `error.hint` to stderr, and an interrupt exits 130. A `memory_budget` error includes the byte counts when the plan exceeds capacity. Omit the prompt to read stdin, and pass `--max-new 1` to stop after prefill. `resolve --catalog` matches the suffix alone; plain `resolve` also needs an eligible device and checks its placement, health and memory plan. `doctor REPO --path DIR` checks a full local export and reports the inventory. An empty `devices` array means there is no eligible session in that mode.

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
directory. A manager bundle alone supplies metadata. The device command is in the
[quickstart](#quickstart-for-agents).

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

Standalone `DEVICE=ARIES` and `DEVICE=DXM1` backends for `tinygrad 0.14.0` live in [XylolabsInc/tinygrad-xyloNPU](https://github.com/XylolabsInc/tinygrad-xyloNPU).

## Hardware checks

Only the Tensix row went through xyloNPU itself. The other rows ran the same exports or compiled graphs with each vendor runtime's own tool.

| Target | What ran | Result |
| --- | --- | --- |
| Tenstorrent Blackhole | One chat with `xylo-npu run` on one chip (Qwen3-0.6B BFP4, 2026-12-22), after the offline test suite | The reply was the same as the FP32 model's. BFP8, several chips, `-tt-model` bundles and `serve` have not run on a card |
| Mobilint ARIES (MLA100) | 8 projection graphs of a Llama-3.2-1B pack with `aries-rt pack-probe` | All 8 match the host simulator bit for bit |
| DEEPX DX-M1 | 4 frames of one compiled graph with `dx_open_rt` | All 10,240 output values match `dxcc-sim` bit for bit |
| Qualcomm QCS6490 DragonWing | Qwen3-0.6B with the standalone QNN runner | Both test prompts answered correctly |

xyloNPU also parsed 132 `-QC` export manifests without a device: it accepted all 45 LLM exports and rejected the 87 others.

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
