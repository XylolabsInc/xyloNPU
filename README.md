<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/hero-dark.svg">
    <img src="assets/hero-light.svg" alt="xyloNPU: one LLM runtime for NPUs (DEEPX DX-M1, Mobilint ARIES, Tenstorrent Tensix, QCS6490 DragonWing, Apple Neural Engine)" width="100%">
  </picture>
</p>

<h1 align="center">xyloNPU</h1>

<p align="center">
  <a href="https://github.com/XylolabsInc/xyloNPU/releases"><img src="https://img.shields.io/github/v/release/XylolabsInc/xyloNPU?color=0969da" alt="Latest release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-555555" alt="Apache-2.0 license"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.14%2B-555555" alt="Python 3.14 or newer"></a>
  <a href="#slowstart-for-humans"><img src="https://img.shields.io/badge/Rust-1.100%2B-555555" alt="Rust 1.100 or newer"></a>
  <br>
  <a href="docs/backends.md#deepx-dx-m1"><img src="https://img.shields.io/badge/DEEPX%20DX--M1-0969da" alt="DEEPX DX-M1"></a>
  <a href="docs/backends.md#mobilint-aries"><img src="https://img.shields.io/badge/Mobilint%20ARIES-0969da" alt="Mobilint ARIES"></a>
  <a href="docs/backends.md#tenstorrent-tensix"><img src="https://img.shields.io/badge/Tenstorrent%20Tensix-0969da" alt="Tenstorrent Tensix"></a>
  <a href="docs/backends.md#qcs6490-dragonwing"><img src="https://img.shields.io/badge/QCS6490%20DragonWing-0969da" alt="QCS6490 DragonWing"></a>
  <a href="docs/backends.md#apple-neural-engine"><img src="https://img.shields.io/badge/Apple%20Neural%20Engine-0969da" alt="Apple Neural Engine"></a>
</p>

xyloNPU runs text generation from Hugging Face model exports, with backends for DEEPX DX-M1, Mobilint ARIES, Tenstorrent Tensix, QCS6490 DragonWing and Apple Neural Engine. The end of the Hugging Face repo name (such as `-DEEPX`) picks the backend. Use it from the command line, from Python, or through a local OpenAI-style chat server.

Whole models run on Mobilint ARIES (the MLA100 card), DEEPX DX-M1 and Tenstorrent cards, one card at a time. On MLA100 and DX-M1 the NPU does the matrix projections and the LM head, and the host does the rest of each step, including attention over the KV cache ([split](docs/backends.md)). QCS6490 uses the export's QNN runner on the board.

On a Mac with Apple silicon and macOS 15 or later, the optional `ane` backend runs `-CoreML` language models on the Neural Engine. Core ML gives a few operations to the CPU. See [Mac setup](docs/agent-quickstart.md#mac-setup).

## Quickstart with agents

Give your coding agent this prompt:

```text
Set up https://github.com/XylolabsInc/xyloNPU by following its docs/agent-quickstart.md
```

## Slowstart for humans

These steps are for Ubuntu or Debian on x86-64, with a CPU that has AVX2 and FMA. They install a C compiler, Rust, [uv](https://docs.astral.sh/uv/) and xyloNPU, then send one prompt in mock mode, which prints a scripted reply. You need no card and no model:

```sh
sudo apt update && sudo apt install -y build-essential curl git
curl -sSf https://sh.rustup.rs | sh -s -- -y
. "$HOME/.cargo/env"
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"

git clone --branch v0.5.0 --depth 1 https://github.com/XylolabsInc/xyloNPU.git && cd xyloNPU
uv venv --python 3.14 && . .venv/bin/activate
uv pip install .
xylo-npu run fixture/tiny-DEEPX "Hello" --mock
```

```text
mock dx-m1
```

With an MLA100 and its [driver](https://github.com/XylolabsInc/aries-open-driver), rebuild with the ARIES backend, download a model and run it. For a DX-M1, build with `--features dxm1`, install its [driver](https://github.com/XylolabsInc/dx-open-driver) and use `Xylolabs/Qwen3-0.6B-DEEPX`. Both backends need Rust 1.100 or newer. A build with the `aries` feature contains mblt-open-runtime, which is under the Xylolabs Proprietary License; xyloNPU's own source stays Apache-2.0.

```sh
MATURIN_PEP517_ARGS="--features aries" uv pip install --reinstall-package xylo-npu '.[exports]'
xylo-npu fetch Xylolabs/Qwen3-1.7B-Mobilint-ARIES
xylo-npu run Xylolabs/Qwen3-1.7B-Mobilint-ARIES "Hello"
xylo-npu serve --model Xylolabs/Qwen3-1.7B-Mobilint-ARIES
```

On a Mac with Apple silicon, install Rust and [uv](https://docs.astral.sh/uv/), clone the repo as above, and build with the `ane` feature:

```sh
uv venv --python 3.14 && . .venv/bin/activate
MATURIN_PEP517_ARGS="--features ane" uv pip install '.[exports]'
xylo-npu fetch Xylolabs/Qwen3-0.6B-CoreML
xylo-npu run Xylolabs/Qwen3-0.6B-CoreML "Hello"
```

[Qwen3-1.7B](https://huggingface.co/Xylolabs/Qwen3-1.7B-CoreML) runs the same way with `Xylolabs/Qwen3-1.7B-CoreML`.

`serve` answers OpenAI-style chat requests on `http://127.0.0.1:8000/v1`, with streaming, and keeps the model loaded between requests. [Usage](docs/usage.md) covers the server, downloaded exports and JSON output; [Backends](docs/backends.md) covers what each chip supports.

## Chips

| Chip | Repo name ends in | Input | Mock | Simulator | Hardware |
| --- | --- | --- | --- | --- | --- |
| [DEEPX DX-M1](docs/backends.md#deepx-dx-m1) | `-DEEPX` | text | yes | no | build option |
| [Mobilint ARIES](docs/backends.md#mobilint-aries) | `-Mobilint-ARIES` | text | yes | build option | build option |
| [Tenstorrent Tensix](docs/backends.md#tenstorrent-tensix) | `-Tenstorrent-Tensix` | text | no | ttsim | yes |
| [QCS6490 DragonWing](docs/backends.md#qcs6490-dragonwing) | `-QC` | text, image, audio | yes | no | QNN worker |
| [Apple Neural Engine](docs/backends.md#apple-neural-engine) | `-CoreML` | text | yes | no | macOS build option |

For `-tt-model` bundles xyloNPU only checks the metadata.

## Hardware checks

| Target | What ran | Result |
| --- | --- | --- |
| Tenstorrent Blackhole | One chat with `xylo-npu run` on one chip (Qwen3-0.6B BFP4, 2026-12-22) | Same reply as the FP32 model |
| Mobilint MLA100, firmware 1.2.8 | Qwen3-1.7B, `qwen3_1p7b_w6a16o16_global8.mxqpack` (2026-12-23) | Five prompts with `run`, one of them 1,233 tokens long, with 2 to 64 generated tokens: token IDs and text equal `aries-rt pack-llm`. Four of them with `serve`: same text |
| DEEPX DX-M1, firmware 2.8.1, driver `dxm1-open` 3.2.3 | Qwen3-0.6B, xyloNPU v0.2.0 (2026-12-24) | Four prompts of 13 to 31 tokens with `run`, 2 to 64 generated tokens: token IDs and text equal `dx_open_llm`. Three of them with `serve`: same text |
| Apple M4 (Mac mini), macOS 27.3 | [Qwen3-0.6B](https://huggingface.co/Xylolabs/Qwen3-0.6B-CoreML) and [Qwen3-1.7B](https://huggingface.co/Xylolabs/Qwen3-1.7B-CoreML), 8-bit, contexts of 1,024 and 2,048 tokens (2026-12-27) | 32 questions in English and Korean with `serve`: at 2,304 of 2,338 positions (0.6B) and 3,060 of 3,083 (1.7B) the FP32 model would have picked the same next token. Both contexts gave the same text, also after pauses of up to 30 s |
| QCS6490 DragonWing | `run` and `serve` on the board with [Qwen3-0.6B-QC](https://huggingface.co/Xylolabs/Qwen3-0.6B-QC) and [Llama-3.2-1B-Instruct-QC](https://huggingface.co/Xylolabs/Llama-3.2-1B-Instruct-QC) (2026-12-30) | `run` returned the same token IDs as the export's own runner, and `serve` answered two requests with the model kept loaded |

On the MLA100, DX-M1 and Mac, the server kept the model loaded between requests, including after a client left during a reply.

## Related

[tinygrad-xyloNPU](https://github.com/XylolabsInc/tinygrad-xyloNPU) adds DX-M1, Tensix and QCS6490 DragonWing backends to tinygrad 0.15.0.

## License

[Apache-2.0](LICENSE), with a [NOTICE](NOTICE). Models and vendor runtimes keep their own licenses.

## Trademarks

This independent community project has no affiliation with, endorsement from, or sponsorship by Tenstorrent Inc., DEEPX Co., Ltd., Mobilint, Inc., Qualcomm Incorporated, or Apple Inc. Tenstorrent, Tensix, Blackhole, Wormhole, DEEPX, DX-M1, Mobilint, ARIES, Qualcomm, Dragonwing, Hexagon, Apple, and Core ML are trademarks or registered trademarks of their respective owners.
