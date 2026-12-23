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
  <a href="#quickstart-for-humans"><img src="https://img.shields.io/badge/Rust-1.85%2B-555555" alt="Rust 1.85 or newer"></a>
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

## Quickstart for humans

These steps are for Ubuntu or Debian on x86-64, with a CPU that has AVX2 and FMA. They install a C compiler, Rust, [uv](https://docs.astral.sh/uv/) and xyloNPU, then send one prompt in mock mode, which prints a scripted reply. You need no card and no model:

```sh
sudo apt install -y build-essential curl git
curl -sSf https://sh.rustup.rs | sh -s -- -y
. "$HOME/.cargo/env"
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"

git clone --branch v0.2.0 --depth 1 https://github.com/XylolabsInc/xyloNPU.git && cd xyloNPU
uv venv --python 3.14 && . .venv/bin/activate
uv pip install .
xylo-npu run fixture/tiny-DEEPX "Hello" --mock
```

```text
mock dx-m1
```

With an MLA100 and its [driver](https://github.com/XylolabsInc/aries-open-driver), rebuild with the ARIES backend, download a model and run it. For a DX-M1, build with `--features dxm1`, install its [driver](https://github.com/XylolabsInc/dx-open-driver) and use `Xylolabs/Qwen3-0.6B-DEEPX`. Both backends need Rust 1.100 or newer.

```sh
MATURIN_PEP517_ARGS="--features aries" uv pip install --reinstall-package xylo-npu '.[exports]'
xylo-npu fetch Xylolabs/Qwen3-1.7B-Mobilint-ARIES
xylo-npu run Xylolabs/Qwen3-1.7B-Mobilint-ARIES "Hello"
xylo-npu serve --model Xylolabs/Qwen3-1.7B-Mobilint-ARIES
```

`serve` answers OpenAI-style chat requests on `http://127.0.0.1:8000/v1`, with streaming, and keeps the model loaded between requests. [Usage](docs/usage.md) covers the server, downloaded exports and JSON output; [Backends](docs/backends.md) covers what each chip supports.

## Quickstart for agents

Start Claude Code, Codex or another coding agent in an empty folder and paste this:

```text
Set up https://github.com/XylolabsInc/xyloNPU for me.
Read README.md, AGENTS.md and docs/agent-quickstart.md there first, then follow
docs/agent-quickstart.md. Show me the real output of the smoke test. It should end with:
mock dx-m1
Ask me before you use sudo, install a driver or open a card.
```

[docs/agent-quickstart.md](docs/agent-quickstart.md) has the host checks, install steps with fixed versions and fixes for common errors.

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
