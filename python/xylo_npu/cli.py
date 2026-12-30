# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

import argparse
import json
import shlex
import signal
import sys
from dataclasses import asdict
from pathlib import Path

from . import Runtime, exports, installed
from ._core import BudgetError
from .api import Files
from .server import MOCK_MODELS, server


class Parser(argparse.ArgumentParser):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, allow_abbrev=False, **kwargs)

    def error(self, message):
        raise ValueError(message)


def _runtime(args) -> tuple[Runtime, int | None]:
    mode = "mock" if args.mock else "sim" if args.sim else "device"
    repo = getattr(args, "repo", None)
    plugins, max_new = None, None
    paths = {}
    if getattr(args, "tensix", None) is not None:
        from .plugins import tensix

        if not repo or Runtime(mode=mode).plugin(repo).name != "tensix" or args.path:
            raise ValueError("--tensix needs a Tensix ID and supplies its own path")
        export, max_new = tensix.export_from_args(repo, shlex.split(args.tensix))
        plugins = [p for p in installed(mode) if p.name != "tensix"]
        plugins.append(tensix.plugin(export))
        paths[repo] = export.directory
    for item in args.path or ():
        if not repo and args.command != "serve":
            raise ValueError("--path needs a repo")
        name, sep, path = item.partition("=")
        if not sep or "/" not in name or name.startswith(("/", ".", "~")):
            if not repo:
                raise ValueError("use --path REPO=PATH with serve")
            name, path = repo, item
        if name in paths or not path:
            raise ValueError(f"specify one nonempty --path for {name}")
        if name not in (
            [repo] if repo else args.model or (MOCK_MODELS if args.mock else ())
        ):
            raise ValueError(f"--path names an unrequested model {name}")
        paths[name] = Path(path)
    qc_python = args.qc_python
    if args.qc_runner is not None and qc_python is None:
        raise ValueError("--qc-runner needs --qc-python")
    if qc_python is not None:
        from .plugins import qcs6490

        selected = [repo] if repo else getattr(args, "model", None) or []
        if (
            mode != "device"
            or getattr(args, "catalog", False)
            or (selected and not any(name.endswith("-QC") for name in selected))
        ):
            raise ValueError("--qc-python needs a -QC export in device mode")
        plugins = [
            p
            for p in (installed(mode) if plugins is None else plugins)
            if p.name != "qcs6490"
        ]
        plugins.append(qcs6490.plugin(qcs6490.WorkerConfig(qc_python, args.qc_runner)))
    keep = args.command == "serve"
    runtime = Runtime(mode=mode, plugins=plugins, exports=paths, keep_loaded=keep)
    return runtime, max_new


def _parser() -> Parser:
    parser = Parser(prog="xylo-npu")
    parser.add_argument(
        "--json", action="store_true", help="machine-readable results and errors"
    )
    commands = parser.add_subparsers(required=True, dest="command")
    run = commands.add_parser("run", help="generate one reply")
    run.add_argument("repo")
    run.add_argument("prompt", nargs="?", help="defaults to stdin")
    media = run.add_mutually_exclusive_group()
    media.add_argument("--image", type=Path, help="image file for a QCS6490 vision export")
    media.add_argument("--audio", type=Path, help="WAV file for a QCS6490 speech export")
    run.add_argument(
        "--max-new", type=int, help="limit generated token IDs, including a stop ID"
    )
    resolve = commands.add_parser(
        "resolve", help="check placement, budget and local export"
    )
    resolve.add_argument("repo")
    resolve.add_argument(
        "--catalog", action="store_true", help="match only the suffix, without a device"
    )
    doctor = commands.add_parser(
        "doctor",
        help="list available devices or validate a local export",
        description="Native Core ML requires an ane build, macOS 15 or later, and a Neural Engine.",
    )
    doctor.add_argument("repo", nargs="?")
    serve = commands.add_parser("serve", help="serve local chat completions")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--model", action="append", help="allowed HF ID, repeatable")
    for command in (run, resolve, serve, doctor):
        modes = command.add_mutually_exclusive_group()
        modes.add_argument("--mock", action="store_true", help="scripted IDs only")
        modes.add_argument(
            "--sim", action="store_true", help="a vendor runtime's host simulator"
        )
        command.add_argument(
            "--path",
            action="append",
            metavar="[REPO=]PATH",
            help="local export directory or file instead of the Hub cache",
        )
        command.add_argument(
            "--qc-python", type=Path, metavar="PY", help="Python with onnxruntime-qnn"
        )
        command.add_argument(
            "--qc-runner",
            type=Path,
            metavar="DIR",
            help="local QNN runner source directory",
        )
    for command in (run, resolve, doctor):
        command.add_argument(
            "--tensix",
            metavar="ARGS",
            help="tensix-runner run arguments: EXPORT_DIR --python PY --stop ID "
            "--budget AVAIL WEIGHTS KV WORK [--max-seq N --device-id N ...]",
        )
    fetch = commands.add_parser("fetch", help="download the files a backend reads")
    fetch.add_argument("repo")
    fetch.add_argument("--revision")
    fetch.add_argument("--local-dir", type=Path)
    choice = fetch.add_mutually_exclusive_group()
    choice.add_argument(
        "--include", action="append", metavar="PATTERN", help="replace file patterns"
    )
    choice.add_argument(
        "--file",
        action="append",
        metavar="NAME",
        help="this file and the manifest, for repos with several variants",
    )
    for command in (run, resolve, serve, doctor, fetch):
        command.add_argument(
            "--json",
            action="store_true",
            default=argparse.SUPPRESS,
            help="machine-readable results and errors",
        )
    return parser


def _explain(info: dict) -> None:
    """Say what a hybrid session leaves to the host, on stderr to keep stdout clean."""
    if info.get("npu"):
        print(f"NPU:  {info['npu']}\nhost: {info['host']}", file=sys.stderr)


def _execute(args) -> None:
    if args.command == "fetch":
        plugin = Runtime().plugin(args.repo)
        manifest = plugin.fetch_manifest
        revision = args.revision
        if plugin.fetch_files and not args.include:
            path = plugin.fetch_files(args.repo, args.file, revision, args.local_dir)
            print(
                json.dumps({"repo": args.repo, "path": str(path)})
                if args.json
                else path
            )
            return
        if args.include:
            files = Files(tuple(args.include))
        elif args.file:
            files = Files((*manifest, *args.file))
        elif plugin.default_files:
            path = exports.fetch(
                args.repo, Files(manifest), revision=revision, local_dir=args.local_dir
            )
            # Take the files from the commit whose manifest was read.
            if args.local_dir is None:
                revision = path.name
            files = Files((*manifest, *plugin.default_files(path)))
        elif plugin.files is None:
            raise ValueError(f"{plugin.name} names no files, pass --include")
        else:
            files = plugin.files
        path = exports.fetch(
            args.repo, files, revision=revision, local_dir=args.local_dir
        )
        print(json.dumps({"repo": args.repo, "path": str(path)}) if args.json else path)
        return
    runtime, tensix_max_new = _runtime(args)
    if args.command == "doctor":
        print(
            json.dumps(runtime.inspect(args.repo) if args.repo else runtime.inventory())
        )
    elif args.command == "serve":
        with server(runtime, args.model, args.port) as httpd:
            url = f"http://127.0.0.1:{httpd.server_port}/v1"
            print(
                json.dumps({"url": url, "mode": runtime.mode})
                if args.json
                else f"Listening on {url}",
                flush=True,
            )
            try:
                httpd.serve_forever()
            finally:
                runtime.close()
    elif args.command == "resolve":
        if args.catalog:
            if args.path or args.tensix:
                raise ValueError("use doctor REPO --path DIR to check an export")
            backend = runtime.plugin(args.repo).name
            print(
                json.dumps({"repo": args.repo, "backend": backend})
                if args.json
                else backend
            )
            return
        info = runtime.inspect(args.repo, require_device=True)
        if args.json:
            print(json.dumps(info))
        else:
            print(info["backend"], info["device"], info["path"] or "-", sep="\t")
            _explain(info)
    else:
        prompt = args.prompt
        if prompt is None:
            prompt = "" if args.image is not None or args.audio is not None else sys.stdin.read()
        reply = runtime.chat(
            args.repo,
            [{"role": "user", "content": prompt}],
            image=args.image,
            audio=args.audio,
            max_new=args.max_new if args.max_new is not None else tensix_max_new,
            stream=None if args.json else lambda text: print(text, end="", flush=True),
        )
        print(json.dumps(asdict(reply)) if args.json else "")
        if not args.json and reply.placement == "hybrid":
            plugin = runtime.plugin(args.repo)
            _explain({"npu": plugin.npu_work, "host": plugin.host_work})


def diagnostic(error: Exception) -> dict:
    message = str(error)
    if isinstance(error, BudgetError):
        code, hint = (
            "memory_budget",
            "Check available, packed weights, KV and workspace bytes. Reduce context or choose a smaller export.",
        )
    elif isinstance(error, FileNotFoundError):
        code, hint = (
            "missing_artifact",
            "Check --path and fetch the missing files from the same export revision.",
        )
    elif message.startswith("unrecognized export suffix"):
        code, hint = (
            "unsupported_suffix",
            "Use a case-sensitive suffix from xylo-npu doctor.",
        )
    elif message.startswith("ambiguous export suffixes"):
        code, hint = "ambiguous_suffix", "Use exactly one export suffix."
    elif message.startswith("expected a namespace/model"):
        code, hint = (
            "invalid_repo",
            "Use a namespace/model ID and supply a local directory with --path.",
        )
    elif message.startswith("no available"):
        code, hint = (
            "unavailable",
            "Check xylo-npu doctor for installed backends. Try --mock for a fixture.",
        )
        if "tensix" in message:
            hint = "Supply --tensix with a reserved worker, or use resolve --catalog to check the ID."
        elif "aries" in message or "dx-m1" in message:
            hint = "A card needs its driver, a build with the aries or dxm1 feature, and the export (xylo-npu fetch REPO). Use --mock for a fixture. Only ARIES supports --sim here."
    elif isinstance(error, OSError):
        code, hint = "io_error", "Check file permissions and the loopback port."
    elif isinstance(error, RuntimeError):
        code, hint = (
            "backend_error",
            "Check the selected mode and xylo-npu doctor output.",
        )
    else:
        code, hint = (
            "invalid_input",
            "Check the command options and the selected export manifest.",
        )
    return {"code": code, "message": message, "hint": hint}


def _exit_on(*signals) -> None:
    """End through the normal clean-up, so a stopped process closes its card first."""
    for number in signals:
        # `nohup` starts us with SIGHUP ignored; keep that.
        if signal.getsignal(number) is not signal.SIG_IGN:
            signal.signal(number, lambda n, _: sys.exit(128 + n))


def main() -> None:
    _exit_on(signal.SIGTERM, signal.SIGHUP)
    try:
        _execute(_parser().parse_args())
    except (
        ValueError,
        TypeError,
        RuntimeError,
        OSError,
        OverflowError,
        ImportError,
    ) as error:
        problem = diagnostic(error)
        if "--json" in sys.argv or sys.argv[1:2] == ["doctor"]:
            print(json.dumps({"error": problem}), file=sys.stderr)
        else:
            print(f"xylo-npu: {problem['message']}\n{problem['hint']}", file=sys.stderr)
        sys.exit(2)
    except KeyboardInterrupt:
        sys.exit(130)
