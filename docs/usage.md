<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Usage

Install xyloNPU with the [README](../README.md) first.

## Modes

| Option | What runs |
| --- | --- |
| `--mock` | Scripted token IDs. No model math |
| `--sim` | A vendor runtime's host simulator: ARIES, or Tensix with a ttsim worker |
| neither | A card. Only Tensix has one in v0.1.0 |

A session that reports a different placement from the one you asked for is refused before any weights load.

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

The server listens on loopback and handles one text chat at a time with greedy decoding. It accepts `max_completion_tokens` or `max_tokens`, and rejects fields it doesn't know. `--model` names a model to serve and can be repeated; `--path REPO=PATH` points one at local files. The server resolves every model before it starts. A downloaded ARIES pack takes a single user message, with no system prompt or earlier turns. `serve` has no `--tensix` option, so it cannot open a card.

## Downloaded exports

`fetch` downloads the files a backend reads. The other commands use the Hugging Face cache or `--path` and never download.

```sh
uv pip install '.[exports]'
xylo-npu fetch Xylolabs/Qwen3.5-0.8B-Mobilint-ARIES     # 1.3 GB
xylo-npu doctor Xylolabs/Qwen3.5-0.8B-Mobilint-ARIES
```

`doctor` checks the files against the export's SHA-256 manifest and reports what it holds. The manifest and the files must come from the same revision.

Two backends differ:

- For QC, `fetch` gets only the metadata the mock needs. Add `--include '*'` before a full `doctor` check.
- For Tensix, `fetch` needs `--include` with the files you want, and the cache is not searched. Pass `--path` to `doctor` and `--tensix` to `run`.

What `--path` should point at:

| Export | Path |
| --- | --- |
| ARIES | A directory with one top-level `.mxqpack`, or the exact file when you want another variant. `MANIFEST` stays at the export root |
| DEEPX | The directory with `MANIFEST.json`, `pack/` and `graphs/`. `doctor` also takes a single `.dxnn` file |
| Tensix | A packed variant such as `bfp4-packed/`, a directory whose `manifest.json` lists SHA-256 digests, or a `-tt-model` bundle. A bundle holds metadata only; its weights are a separate download |
| QC | The directory with `MANIFEST` and the QNN `manifest.json` |

## Commands and output

| Command | What it does |
| --- | --- |
| `run REPO [PROMPT]` | Generates one reply. Reads the prompt from stdin if you leave it out. `--max-new 1` stops after prefill |
| `serve` | Starts the chat server |
| `resolve REPO` | Picks a device and checks its health and memory plan. `--catalog` matches the suffix only |
| `doctor [REPO]` | Lists the backends, or checks a downloaded export. An empty `devices` list means nothing can run in that mode; Tensix lists a chip only with `--tensix` |
| `fetch REPO` | Downloads an export |

With `--json`, a successful command prints one JSON object to stdout. Errors exit with 2; with `--json` they write `error.code`, `error.message` and `error.hint` to stderr. When a model does not fit, the code is `memory_budget` and the message gives the byte counts. Ctrl-C exits with 130.
