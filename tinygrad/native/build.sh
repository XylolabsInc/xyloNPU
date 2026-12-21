#!/usr/bin/env bash
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
set -euo pipefail
runtime=${1:?usage: build.sh DX_OPEN_RUNTIME OUTPUT_DIRECTORY}
out=${2:?missing output directory}
here=$(cd -- "$(dirname -- "$0")" && pwd)
mkdir -p -- "$out"
scratch=$(mktemp -d "${TMPDIR:-/tmp}/xylo-native.XXXXXXXX")
trap 'rm -rf -- "$scratch"' EXIT

cargo build --manifest-path "$runtime/runtime/Cargo.toml" --offline --locked \
  -p dx-rt --target-dir "$scratch"
target="$scratch/debug"
# Cargo supports both a shared deps directory and per-crate output directories.
flags=()
for dir in "$target"/deps "$target"/build/*/*/out; do
  if [[ -d "$dir" ]]; then flags+=(-L "dependency=$dir"); fi
done
rustc --edition=2024 -D warnings --extern "dx_rt=$target/libdx_rt.rlib" \
  "${flags[@]}" "$here/chain.rs" -o "$out/xylo-dx-chain"
