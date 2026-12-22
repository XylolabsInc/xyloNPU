<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# AGENTS.md

Guide for automated agents working in `xyloNPU`. To install and try it, follow the quickstart in [README.md](README.md#quickstart-for-agents).

## Repository map

- `core`: the Rust scheduler. `bindings`: its Python module. `backends/aries`, `backends/dxm1`: optional native backends.
- `python/xylo_npu`: the CLI, the server and the plugins, one per device family.
- `tests`: they run without a device.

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

## Rules

- Use `--mock` unless the user asks for hardware. Ask before you pass `--tensix`: it starts a worker that opens a chip.
- Pick the backend from the repo suffix, and keep `resolve` refusing a device path that isn't offered.
- The server listens on loopback only. Don't change that without being asked.
