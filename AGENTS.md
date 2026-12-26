<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# AGENTS.md

For working on the code. To install and try xyloNPU, follow [docs/agent-quickstart.md](docs/agent-quickstart.md).

## Repository map

- `core` holds the Rust scheduler and `bindings` builds its Python module. The optional native backends live in `backends/ane`, `backends/aries` and `backends/dxm1`.
- `python/xylo_npu`: the CLI, the server and the plugins, one per device family.
- `tests` covers the CLI and runtime with mocks, with separate fixtures for native execution.
- `docs`: [usage](docs/usage.md) and [backends](docs/backends.md).

## Standard commands

In the quickstart's environment:

```sh
uv pip install '.[tensix,exports]' pytest ruff
cargo test --locked --workspace
cargo clippy --locked --workspace --all-targets --all-features -- -D warnings
python -B -m pytest -p no:cacheprovider -W error
ruff check --no-cache .
```

`--all-features` needs Rust 1.100 or newer.

Some tests need a downloaded export and skip without one. Set the variable to its directory:

| Variable | Export |
| --- | --- |
| `XYLO_NPU_ARIES_EXPORT` | `Xylolabs/Qwen3.5-0.8B-Mobilint-ARIES`, with the `aries` feature |
| `XYLO_NPU_DEEPX_EXPORT` | `Xylolabs/Qwen3-0.6B-DEEPX`, with the `dxm1` feature |
| `XYLO_NPU_QC_EXPORT` | `Xylolabs/Llama-3.2-1B-Instruct-QC` |
| `XYLO_NPU_ANE_FIXTURE` | The stock Core ML fixture from `tests/build_ane_fixture.py` |
| `XYLO_NPU_ANE_HEAD_FIXTURE` | The same builder with `--stateless-head` |
| `XYLO_NPU_ANE_WEIGHTED_FIXTURE` | The same builder with `--weighted` |
| `XYLO_NPU_ANE_FAULT_FIXTURES` | A directory of Core ML fixtures named for the builder's `--fault` values |

`ARIES_RT`, the path of an `aries-rt` binary of the pinned version, also compares token IDs with it on the simulator.

The native Core ML tests require an `ane` build and a Neural Engine. The real export comparison takes `XYLO_NPU_ANE_PARTIAL_FIXTURE`, `XYLO_NPU_ANE_PARTIAL_PROMPTS` and `XYLO_NPU_ANE_PARTIAL_RESULTS` for the export, prompt IDs and the full Core ML reference report with the same continuation fed into both paths.

The Rust simulator test reads `XYLO_NPU_ARIES_PACK`, the path of a `.mxqpack` file: `cargo test --release -p xylo-npu-aries`.

## Rules

- Use `--mock` unless the user asks for hardware. Ask before you run `run` or `serve` without `--mock` or `--sim`, or pass `--tensix`: they open a card.
- Pick the backend from the repo suffix, and keep `resolve` refusing a device path that isn't offered.
- The server listens on loopback only. Don't change that without being asked.
