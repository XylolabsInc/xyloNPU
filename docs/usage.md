<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Usage

Install xyloNPU with the [README](../README.md) first.

## Modes

| Option | What runs |
| --- | --- |
| `--mock` | Scripted token IDs. No model math |
| `--sim` | ARIES CPU simulator or Tensix with a ttsim worker |
| neither | MLA100, DX-M1, a Tenstorrent chip or Core ML on macOS |

A session that reports a different placement from the one you asked for is refused before any weights load.

## Run on a card

You need the card's driver, a build with the backend's [feature](backends.md#native-features) and a downloaded export:

```sh
xylo-npu fetch Xylolabs/Qwen3-1.7B-Mobilint-ARIES     # 2 GB
xylo-npu resolve Xylolabs/Qwen3-1.7B-Mobilint-ARIES   # aries  /dev/aries0  <path>
xylo-npu run Xylolabs/Qwen3-1.7B-Mobilint-ARIES "Hello"
```

The text prints as it is generated. `resolve` and `run` then say on stderr which work the NPU did and which the host did. With `--json`, `placement` is `on_device` when the whole model runs on the card and `hybrid` when it is split. [Backends](backends.md) has the split for each chip.

One process can use a card at a time. `resolve` and `doctor` check for the device node without opening it.

## Run a Core ML export on a Mac

Use [Mac setup](agent-quickstart.md#mac-setup) to install the `ane` build and the `exports` extra. Set `repo` to the export's repo ID and `export_dir` to the directory containing `ane.json`.

```sh
repo=example/chat-CoreML
export_dir=/path/to/local/export
xylo-npu doctor "$repo" --path "$export_dir"
xylo-npu run "$repo" "Hello" --path "$export_dir" --max-new 32
xylo-npu serve --model "$repo" --path "$repo=$export_dir"
```

`doctor` verifies `ane.json` and the files it lists. It reports when native Core ML is unavailable. On a Mac the first `run` or chat request compiles uncached packages.

With `XYLO_NPU_ANE_PLAN=1`, `run` and `serve` report on stderr where Core ML prefers to run operations, or why a plan is unavailable. Collecting plans can slow startup and use extra disk space on each start.

For exports with `cache_block`, the runtime starts by loading the functions needed for the prompt and the first tokens. Once it has selected the first token, `serve` and Python with `keep_loaded=True` load the remaining functions in the background one at a time, decode functions first. A reply can start a load sooner if it needs the function. With `run`, the runtime can start loading the next decode window from offset 385 in a 512-slot block if the reply can reach the next block. Core ML can take minutes to prepare a function on first use. If a reply has to wait half a second for one of these functions, stderr names it once for that wait. The limit is 600 seconds per required function, including any retry. Each reply starts with a fresh KV cache.

## Chat server

```sh
xylo-npu serve --mock --port 8000 --json
```

It prints one JSON line with its URL when it is ready. From a second terminal:

```sh
curl http://127.0.0.1:8000/v1/models
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"fixture/tiny-DEEPX","messages":[{"role":"user","content":"Hi"}],"stream":true}'
```

The stream ends with `data: [DONE]`. Leave out `"stream":true` to get one JSON reply.

The server listens on loopback and handles one text chat at a time with greedy decoding. It accepts `max_completion_tokens` or `max_tokens`, and rejects fields it doesn't know. `--model` names a model to serve and can be repeated; `--path REPO=PATH` points one at local files. The server resolves every model before it starts. A downloaded ARIES pack takes a single user message, with no system prompt or earlier turns.

With an MLA100 or DX-M1 export, the first request loads the model, and it stays on the card for later requests. A request for another `--model` replaces it. The server can reuse the model after it rejects a prompt or a streaming client disconnects. It closes the session after an unhandled backend error and loads the model again for the next request. It notices a client that disconnects only while it streams; other replies run to their token limit. Stop the server with Ctrl-C or `kill` to free the card. `serve` has no `--tensix` option, so it cannot open a Tenstorrent chip.

Core ML also keeps the loaded model between requests. Each reply gets fresh state, including the first request after a streaming client disconnects. Stop the server the same way to release the models.

## Downloaded exports

`fetch` downloads the files a backend reads. The other commands use the Hugging Face cache or `--path` and never download.

```sh
uv pip install '.[exports]'
xylo-npu fetch Xylolabs/Qwen3.5-0.8B-Mobilint-ARIES     # 1.3 GB
xylo-npu doctor Xylolabs/Qwen3.5-0.8B-Mobilint-ARIES
```

`doctor` checks the files against the export's SHA-256 manifest and reports what it holds. When a route is available, it also checks that an ARIES pack has a usable chat template, and fails without one even when the files are fine. The manifest and the files must come from the same revision.

ARIES repos can hold several packs. `fetch` takes the first top-level pack in `MANIFEST`, which is the one the model card recommends. When given a directory, `run` uses that pack if present or the sole top-level pack in the directory. To choose a pack explicitly, name it with `fetch --file` and pass the file with `--path`.

Exceptions:

- For QC, `fetch` gets only the metadata the mock needs. Add `--include '*'` before a full `doctor` check.
- For Tensix, `fetch` needs `--include` with the files you want, and the cache is not searched. Pass `--path` to `doctor` and `--tensix` to `run`.

What `--path` should point at:

| Export | Path |
| --- | --- |
| ARIES | The directory with `MANIFEST` and its first `.mxqpack`, or the exact file when you want another variant. `MANIFEST` stays at the export root |
| DEEPX | The directory with `MANIFEST.json`, `pack/` and `graphs/`. `doctor` also takes a single `.dxnn` file |
| Tensix | A packed variant such as `bfp4-packed/`, a directory whose `manifest.json` lists SHA-256 digests, or a `-tt-model` bundle. A bundle holds metadata only; its weights are a separate download |
| QC | The directory with `MANIFEST` and the QNN `manifest.json` |
| Core ML | The directory with `ane.json`, its `.mlpackage` parts and the tokenizer |

## Commands and output

| Command | What it does |
| --- | --- |
| `run REPO [PROMPT]` | Generates one reply. Reads the prompt from stdin if you leave it out. `--max-new 1` selects one token after consuming the entire prompt |
| `serve` | Starts the chat server |
| `resolve REPO` | Picks a device and checks its health and memory plan. `--catalog` matches the suffix only |
| `doctor [REPO]` | Lists the backends or checks a downloaded export. An empty `devices` list means no device is available in that mode. Tensix lists a chip only with `--tensix` |
| `fetch REPO` | Downloads an export |

With `--json`, a successful command prints one JSON object to stdout. For `run` it includes `token_ids`, every selected ID with a final stop ID. Errors exit with 2; with `--json` they write `error.code`, `error.message` and `error.hint` to stderr. When a model does not fit, the code is `memory_budget` and the message gives the byte counts. Ctrl-C exits with 130.
