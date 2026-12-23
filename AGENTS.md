<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# AGENTS.md

For working on the code. To install and try xyloNPU, follow [docs/agent-quickstart.md](docs/agent-quickstart.md).

## Repository map

- `core`: the Rust scheduler. `bindings`: its Python module. `backends/aries`, `backends/dxm1`: optional native backends.
- `python/xylo_npu`: the CLI, the server and the plugins, one per device family.
- `tests`: run without a device.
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

`ARIES_RT`, the path of an `aries-rt` binary of the pinned version, also compares token IDs with it on the simulator.

The Rust simulator test reads `XYLO_NPU_ARIES_PACK`, the path of a `.mxqpack` file: `cargo test --release -p xylo-npu-aries`.

## Rules

- Use `--mock` unless the user asks for hardware. Ask before you run `run` or `serve` without `--mock` or `--sim`, or pass `--tensix`: they open a card.
- Pick the backend from the repo suffix, and keep `resolve` refusing a device path that isn't offered.
- The server listens on loopback only. Don't change that without being asked.
