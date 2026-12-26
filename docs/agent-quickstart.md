<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Set up xyloNPU with a coding agent

Give your coding agent this prompt:

```text
Set up https://github.com/XylolabsInc/xyloNPU by following its docs/agent-quickstart.md
```

Start it in an empty folder.

## For the agent

- Ask the user before you use sudo, install or load a driver, or open a card.
- Read [README.md](../README.md) and [AGENTS.md](../AGENTS.md) first. The steps below clone the repository themselves; git may warn that the release tag "is not a commit", which is harmless.
- Run the prerequisite checks. If something is missing, tell the user and ask before you install it. If not, carry on without asking. Skip everything marked "needs the device" unless the user wants to use a card.
- On macOS, follow [Mac setup](#mac-setup) through the mock smoke test. On Linux, follow [Steps](#steps) through the smoke test. Stop after the smoke test. The Linux test prints:

  ```text
  mock dx-m1
  ```

- Show the user the real output, say whether it matches, and list what you installed and where.

## What to ask for next

- "Start the chat completions server in mock mode and send it a request with curl."
- "Check a downloaded export with xylo-npu doctor and tell me which backend it needs."

## Steps

Last run on Linux x86_64 with Python 3.14.0, Rust 1.100.1 and uv 0.9.8.

```sh
uname -sm                # Linux x86_64
git --version            # any git
uv --version             # uv 0.9.8 in the last run
uv python find 3.14      # a CPython 3.14 path (requires-python >=3.14); uv venv downloads one if missing
rustc --version          # rustc 1.85 or newer; 1.100 or newer with --features aries,dxm1
grep -c -m1 avx2 /proc/cpuinfo   # 1: Linux x86_64 builds target x86-64-v3 (AVX2 and FMA)
cc --version             # any C compiler and linker for Cargo
df -Pk "${TMPDIR:-/tmp}" | awk 'NR==2 {print ($4 >= 1048576) ? "disk-ok" : "need 1 GiB"}'   # disk-ok
tensix-runner info       # needs the device: Tensix route only, prints the device info
```

Install from the `v0.3.0` tag, with the build and the environment in a scratch directory. `Cargo.lock` pins the Rust crates, and the default install has no Python dependencies.

```sh
git clone --branch v0.3.0 --depth 1 https://github.com/XylolabsInc/xyloNPU.git && cd xyloNPU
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

The next command opens a Tenstorrent chip through a [tensix-runner](https://github.com/XylolabsInc/tensix-runner) worker. Reserve the chip first. You have to work out the four byte counts yourself: free chip memory, weights, KV cache and workspace. `151645` is the stop token of this Qwen3 example ([all options](backends.md#tenstorrent-tensix)).

```sh
uv pip install '.[tensix]'
xylo-npu run org/Qwen3-4B-Tenstorrent-Tensix "Hello" --tensix \
  "/exports/Qwen3-4B/bfp4 --python /opt/tt/bin/python --stop 151645 \
   --budget $AVAILABLE $WEIGHTS $KV $WORKSPACE --max-seq 4096 --device-id 1"
```

Common failures:

- `no available dx-m1 device for fixture/tiny-DEEPX`: add `--mock`. A card needs its driver, a build with the `aries` or `dxm1` feature, and the export from `xylo-npu fetch`. `--sim` works for ARIES only ([setup](backends.md#native-features)).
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

## Mac setup

Use an Apple silicon Mac with macOS 15 or later and Python 3.14 or newer. With uv installed, set `wheel` to the path of your macOS wheel built with the `ane` feature.

```sh
wheel=/path/to/xylo_npu_macos.whl
work=$(mktemp -d "${TMPDIR:-/tmp}/xylo-npu.XXXXXX")
uv venv --python 3.14 "$work/venv" && . "$work/venv/bin/activate"
uv pip install "${wheel}[exports]"
```

To build from source, check for Rust and the Xcode Command Line Tools with `rustc --version` and `xcrun --show-sdk-path`.

```sh
git clone --branch main https://github.com/XylolabsInc/xyloNPU.git && cd xyloNPU
work=$(mktemp -d "${TMPDIR:-/tmp}/xylo-npu.XXXXXX") && export CARGO_TARGET_DIR="$work/target"
uv venv --python 3.14 "$work/venv" && . "$work/venv/bin/activate"
MATURIN_PEP517_ARGS="--features ane" uv pip install '.[exports]'
```

Try either installation with these commands.

```sh
xylo-npu doctor --json
xylo-npu run fixture/tiny-CoreML "Hello" --mock
```

`doctor` includes `ane` in `features`. It lists `coreml:0` when Core ML finds a Neural Engine, or gives a reason for the empty device list. The smoke test prints `mock ane`. Core ML comes with macOS. Install `coremltools` separately to build fixtures.

From a source checkout, build a small test package in a separate Python 3.13 environment with `coremltools` 9.0. You can also build it on Linux and copy it to the Mac.

```sh
uv venv --python 3.13 "$work/fixture-venv"
uv pip install --python "$work/fixture-venv/bin/python" coremltools==9.0
"$work/fixture-venv/bin/python" tests/build_ane_fixture.py "$work/tiny-CoreML"
XYLO_NPU_ANE_CACHE="$work/coreml-cache" xylo-npu run fixture/tiny-CoreML 'a b c d e f g h i' \
  --path "$work/tiny-CoreML" --max-new 6 --json
```

The fixture's token IDs should be `[13, 2, 14, 13, 14, 2]`. The native tests in `tests/test_ane.py` read its directory from `XYLO_NPU_ANE_FIXTURE`, and that of a second fixture, built with `--stateless-head`, from `XYLO_NPU_ANE_HEAD_FIXTURE`. The stock fixture checks the six output IDs and 512 bytes of state. See [Usage](usage.md#run-a-core-ml-export-on-a-mac) to run or serve a downloaded export.

Use the same fixture environment to check the block cache on a Mac. The fixture has two layer parts, four 8-slot blocks, and a weighted head. The contiguous fixture supplies the reference tokens.

```sh
"$work/fixture-venv/bin/python" tests/build_ane_fixture.py "$work/blocks-CoreML" --blocks
"$work/fixture-venv/bin/python" tests/build_ane_fixture.py "$work/contiguous-CoreML" --contiguous
uv pip install pytest
XYLO_NPU_ANE_BLOCKS_FIXTURE="$work/blocks-CoreML" \
XYLO_NPU_ANE_CONTIGUOUS_FIXTURE="$work/contiguous-CoreML" \
  python -B -m pytest -p no:cacheprovider tests/test_ane_blocks.py -k 'not bad_compiled'
```
