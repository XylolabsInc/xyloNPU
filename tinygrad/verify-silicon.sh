#!/usr/bin/env bash
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
# Run the same input vectors through CPU, both simulators and both Linux drivers.
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
die() { printf '%s\n' "$*" >&2; exit 1; }
[[ $# -eq 0 || ( $# -eq 1 && $1 == --sim-only ) ]] || die "usage: $0 [--sim-only]"
nodes=(/dev/aries0 /dev/dxrt0)
require_idle() {
  local node rc owners
  for node in "${nodes[@]}"; do
    [[ -c "$node" && -r "$node" && -w "$node" ]] || die "missing or inaccessible device $node"
    if owners=$(fuser "$node" 2>&1); then
      die "busy device $node $owners"
    else
      rc=$?
    fi
    [[ $rc == 1 && -z $owners ]] || die "could not check $node ($rc) $owners"
  done
}

if [[ $# -eq 0 ]]; then
  [[ $(uname -s) == Linux ]] || die "hardware mode requires Linux"
  (( EUID == 0 )) || die "run from a privileged shell so fuser sees all clients"
  command -v fuser >/dev/null || die "install psmisc"
  command -v flock >/dev/null || die "install util-linux"
  exec 9>>/run/lock/xylo-npu-silicon.lock
  flock -n 9 || die "another A/B run holds the lock"
  fuser /run/lock/xylo-npu-silicon.lock >/dev/null 2>&1 || die "fuser failed its open-file check"
  require_idle
fi

for tool in uv clang mxcc aries-rt dxcc dxcc-sim dx_open_rt; do
  command -v "$tool" >/dev/null || die "missing $tool on PATH"
done
scratch=$(mktemp -d "${TMPDIR:-/tmp}/xylo-ab.XXXXXXXX")
trap 'rm -rf -- "$scratch"' EXIT
export TMPDIR="$scratch" XYLO_AB_DIR="$scratch/ab" XDG_CACHE_HOME="$scratch/cache"
export CACHEDB="$scratch/cache/tinygrad.db" DEV=CPU PARALLEL=0
unset DEVICE PYTHONPATH PYTEST_ADDOPTS
mkdir -p "$XYLO_AB_DIR" "$XDG_CACHE_HOME"
if ! command -v xylo-dx-chain >/dev/null; then
  "$here/package/native/build.sh" "${DX_RUNTIME_ROOT:?set DX_RUNTIME_ROOT to the dx-open-runtime clone}" "$scratch/bin"
  export PATH="$scratch/bin:$PATH"
fi
cp -R "$here/package" "$scratch/package"
uv venv --python 3.14 "$scratch/venv"
uv pip install --python "$scratch/venv/bin/python" "$scratch/package[test]"
export VIRTUAL_ENV="$scratch/venv" PATH="$scratch/venv/bin:$PATH"
cd "$scratch"
run_suite() {
  ARIES_BACKEND_MODE=$1 DXM1_BACKEND_MODE=$1 python -m pytest -p no:cacheprovider -q -s --tb=short package/tests
}
run_suite sim
if [[ $# -eq 0 ]]; then
  require_idle
  run_suite device
  require_idle
fi
