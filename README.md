<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/hero-dark.svg">
    <img src="assets/hero-light.svg" alt="xyloNPU: one LLM runtime for NPUs (DEEPX DX-M1, Mobilint ARIES, Tenstorrent Tensix, QCS6490 DragonWing)" width="100%">
  </picture>
</p>

<h1 align="center">xyloNPU</h1>

<p align="center">
  <a href="https://github.com/XylolabsInc/xyloNPU/releases"><img src="https://img.shields.io/github/v/release/XylolabsInc/xyloNPU?color=0969da" alt="Latest release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-555555" alt="Apache-2.0 license"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.14%2B-555555" alt="Python 3.14 or newer"></a>
  <a href="#quickstart-for-agents"><img src="https://img.shields.io/badge/Rust-1.85%2B-555555" alt="Rust 1.85 or newer"></a>
  <br>
  <a href="docs/backends.md#deepx-dx-m1"><img src="https://img.shields.io/badge/DEEPX%20DX--M1-0969da" alt="DEEPX DX-M1"></a>
  <a href="docs/backends.md#mobilint-aries"><img src="https://img.shields.io/badge/Mobilint%20ARIES-0969da" alt="Mobilint ARIES"></a>
  <a href="docs/backends.md#tenstorrent-tensix"><img src="https://img.shields.io/badge/Tenstorrent%20Tensix-0969da" alt="Tenstorrent Tensix"></a>
  <a href="docs/backends.md#qcs6490-dragonwing"><img src="https://img.shields.io/badge/QCS6490%20DragonWing-0969da" alt="QCS6490 DragonWing"></a>
</p>

xyloNPU runs text generation from Hugging Face model exports, with backends for DEEPX DX-M1, Mobilint ARIES, Tenstorrent Tensix and QCS6490 DragonWing. The end of the repo name picks the backend. Use it from the command line, from Python, or through a local OpenAI-style chat server.

Whole models run on Mobilint MLA100, DEEPX DX-M1 and Tenstorrent cards, one card at a time. On MLA100 and DX-M1 the NPU does the matrix projections and the LM head, and the host does the rest of each step, including attention over the KV cache ([split](docs/backends.md)). QCS6490 is mock only.

| Chip | Repo name ends in | Mock | Simulator | Card |
| --- | --- | --- | --- | --- |
| [DEEPX DX-M1](docs/backends.md#deepx-dx-m1) | `-DEEPX` | yes | no | build option |
| [Mobilint ARIES](docs/backends.md#mobilint-aries) | `-Mobilint-ARIES` | yes | build option | build option |
| [Tenstorrent Tensix](docs/backends.md#tenstorrent-tensix) | `-Tenstorrent-Tensix` | no | ttsim | yes |
| [QCS6490 DragonWing](docs/backends.md#qcs6490-dragonwing) | `-QC` | yes | no | no |

`-tt-model` bundles also go to the Tensix backend. xyloNPU can check their metadata, but none has run on a card.

Mock mode prints a scripted reply, so you can try it with no device and no model download. You need uv, Rust 1.85 or newer and a C compiler:

```sh
git clone --branch v0.2.0 --depth 1 https://github.com/XylolabsInc/xyloNPU.git && cd xyloNPU
uv venv --python 3.14 && . .venv/bin/activate
uv pip install .
xylo-npu run fixture/tiny-DEEPX "Hello" --mock     # mock dx-m1
```

With an MLA100 and its [driver](https://github.com/XylolabsInc/aries-open-driver), rebuild with the ARIES backend, download a model and run it. For a DX-M1, use `dxm1`, its [driver](https://github.com/XylolabsInc/dx-open-driver) and `Xylolabs/Qwen3-0.6B-DEEPX`. Both backends need Rust 1.100 or newer.

```sh
MATURIN_PEP517_ARGS="--features aries" uv pip install --reinstall-package xylo-npu '.[exports]'
xylo-npu fetch Xylolabs/Qwen3-1.7B-Mobilint-ARIES
xylo-npu run Xylolabs/Qwen3-1.7B-Mobilint-ARIES "Hello"
xylo-npu serve --model Xylolabs/Qwen3-1.7B-Mobilint-ARIES
```

`serve` answers OpenAI-style chat requests on `http://127.0.0.1:8000/v1`, with streaming, and keeps the model loaded between them.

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

Git may warn that the release tag "is not a commit". That is harmless. The rules for working on the code are in [AGENTS.md](AGENTS.md).

## Quickstart (for agents)

Last run on Linux x86_64 with Python 3.14.0, Rust 1.100.1 and uv 0.9.8.

```sh
uname -sm                # Linux x86_64
uv --version             # uv 0.9.8 in the last run
uv python find 3.14      # a CPython 3.14 path (requires-python >=3.14); uv venv downloads one if missing
rustc --version          # rustc 1.85 or newer; 1.100 or newer with --features aries,dxm1
grep -c -m1 avx2 /proc/cpuinfo   # 1: Linux x86_64 builds target x86-64-v3 (AVX2 and FMA)
cc --version             # any C compiler and linker for Cargo
df -Pk "${TMPDIR:-/tmp}" | awk 'NR==2 {print ($4 >= 1048576) ? "disk-ok" : "need 1 GiB"}'   # disk-ok
tensix-runner info       # needs the device: Tensix route only, prints the device info
```

Install from the `v0.2.0` tag, with the build and the environment in a scratch directory. `Cargo.lock` pins the Rust crates, and the default install has no Python dependencies.

```sh
git clone --branch v0.2.0 --depth 1 https://github.com/XylolabsInc/xyloNPU.git && cd xyloNPU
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
xylo-npu run fixture/tiny-QC "Hello" --mock --json                       # {"text": "mock qcs6490", "backend": "qcs6490", "finish_reason": "stop", "prompt_tokens": 25, "completion_tokens": 13, "placement": "mock", "token_ids": [...]}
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

The next command opens a Tenstorrent chip through a [tensix-runner](https://github.com/XylolabsInc/tensix-runner) worker. Reserve the chip first. You have to work out the four byte counts yourself: free chip memory, weights, KV cache and workspace. `151645` is the stop token of this Qwen3 example ([all options](docs/backends.md#tenstorrent-tensix)).

```sh
uv pip install '.[tensix]'
xylo-npu run org/Qwen3-4B-Tenstorrent-Tensix "Hello" --tensix \
  "/exports/Qwen3-4B/bfp4 --python /opt/tt/bin/python --stop 151645 \
   --budget $AVAILABLE $WEIGHTS $KV $WORKSPACE --max-seq 4096 --device-id 1"
```

Common failures:

- `no available dx-m1 device for fixture/tiny-DEEPX`: add `--mock`. A card needs its driver, a build with the `aries` or `dxm1` feature, and the export from `xylo-npu fetch`. `--sim` works for ARIES only ([setup](docs/backends.md#native-features)).
- `specify a --model with an available device or use --mock`: give `serve` either `--mock` or `--model namespace/model-SUFFIX`.
- `fetching needs the huggingface_hub package`: `uv pip install '.[exports]'`.
- `unrecognized export suffix for foo/bar-XYZ`: suffixes are case-sensitive; `xylo-npu doctor --mock --json` lists them.
- `failed to unpack package` ... `File exists (os error 17)`: two Cargo builds shared one `CARGO_HOME`. Rerun `uv pip install .`.
- `No interpreter found for Python 3.14`: `uv python install 3.14`.

Files:

- `$work/target` is the Cargo build tree, about 80 MB. Crates go to `$CARGO_HOME` (default `~/.cargo`).
- `$work/venv` holds the `xylo-npu` script and the `xylo_npu` package.
- `xylo-npu fetch` writes to the Hugging Face cache (`HF_HOME`, default `~/.cache/huggingface`) or `--local-dir`. No other command downloads anything.
- Results go to stdout. Errors and the `serve` access log go to stderr.

### Slow start (for humans)

Run the four commands at the top of this page. `uv pip install .` compiles the Rust core, and the last command goes through the same CLI, backend lookup and scheduler as a real run. From there:

- [Usage](docs/usage.md): the chat server, downloaded exports, JSON output and exit codes
- [Backends](docs/backends.md): what each chip supports, the ARIES simulator, Tensix options, writing a plugin

## Hardware checks

The first three rows ran through xyloNPU. QCS6490 ran with its own runner.

| Target | What ran | Result |
| --- | --- | --- |
| Tenstorrent Blackhole | One chat with `xylo-npu run` on one chip (Qwen3-0.6B BFP4, 2026-12-22) | Same reply as the FP32 model. BFP8, several chips, `-tt-model` bundles and `serve` have not run on a card |
| Mobilint MLA100, firmware 1.2.8 | Qwen3-1.7B, `qwen3_1p7b_w6a16o16_global8.mxqpack` (2026-12-23) | Five prompts with `run`, one of them 1,233 tokens long, with 2 to 64 generated tokens: token IDs and text equal `aries-rt pack-llm`. Four of them with `serve`: same text |
| DEEPX DX-M1, firmware 2.7.6 | Qwen3-0.6B (2026-12-23) | Four prompts of 13 to 31 tokens with `run`, 2 to 64 generated tokens: token IDs and text equal `dx_open_llm`. Three of them with `serve`: same text |
| QCS6490 DragonWing | Qwen3-0.6B with the standalone QNN runner | Both test prompts answered correctly |

On both cards the server kept the model loaded between requests, also after a client left in the middle of a reply. Not run on these two cards yet: other models, replies over 64 tokens, prompts over 31 tokens on the DX-M1, and DX-M1 exports that swap their prefill and decode graphs. Sampling is not offered; decoding is greedy.

xyloNPU also parsed 132 `-QC` export manifests without a device. It accepted all 45 LLM exports and rejected the 87 others.

## Related

[tinygrad-xyloNPU](https://github.com/XylolabsInc/tinygrad-xyloNPU) has tinygrad 0.14.0 backends for ARIES and DX-M1 (`DEVICE=ARIES`, `DEVICE=DXM1`).

## License

[Apache-2.0](LICENSE), with a [NOTICE](NOTICE). Models and vendor runtimes keep their own licenses.

## Trademarks

Independent community projects; not affiliated with, endorsed by, or sponsored by Tenstorrent Inc., DEEPX Co., Ltd., Mobilint, Inc., or Qualcomm Incorporated. Tenstorrent, Tensix, Blackhole, Wormhole, DEEPX, DX-M1, Mobilint, ARIES, Qualcomm, Dragonwing, and Hexagon are trademarks or registered trademarks of their respective owners.
