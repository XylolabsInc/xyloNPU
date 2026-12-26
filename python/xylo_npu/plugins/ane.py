# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

"""Core ML adapter for stateful, multipart causal language models."""

import errno
import hashlib
import json
import os
import platform
import shutil
import sys
from collections.abc import Callable, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from itertools import chain, repeat
from pathlib import Path
from tempfile import TemporaryDirectory

from .. import _core, exports
from ..api import Budget, Files, Messages, Mode, Plugin, Prompt
from ._ane_manifest import (
    MANIFEST,
    MAX_ACCOUNTED_BYTES,
    TEMPLATE,
    TOKENIZER,
    Layout,
    read_object,
)
from .mock import EOS, ExportText, MockSession

FILES = Files((MANIFEST, "*.mlpackage/*", *TOKENIZER, TEMPLATE))
DEVICE = "coreml:0"
COMPUTE_UNITS = "CPU and Neural Engine"
REPLY = "mock ane"


def package_file(root: Path, package: str, name: str) -> Path:
    target = exports.artifact(root, name)
    base = root.resolve()
    directory = base / package
    # exports.artifact also recognizes Hub blobs outside the snapshot. They
    # are copied into Data as ordinary files before Core ML sees them.
    if directory.resolve() != directory or (
        target.is_relative_to(base) and not target.is_relative_to(directory)
    ):
        raise ValueError(f"{name} points outside its Core ML package")
    return target


def check_package(root: Path, package: str, files: tuple[str, ...]) -> None:
    name = f"{package}/Manifest.json"
    package_file(root, package, name)
    manifest = read_object(root, name)
    items = manifest.get("itemInfoEntries")
    model = manifest.get("rootModelIdentifier")
    if not isinstance(items, dict) or not isinstance(model, str) or model not in items:
        raise ValueError(f"{name} needs a root model in itemInfoEntries")
    declared = set(files)
    for key, item in items.items():
        if not isinstance(item, dict):
            raise TypeError(f"{name} has an invalid package item")
        for field in ("name", "author"):
            if field in item and "/" in exports.relative(item[field]):
                raise ValueError(f"{name} has an invalid item {field}")
        path = f"{package}/Data/{exports.relative(item.get('path'))}"
        if path in declared:
            package_file(root, package, path)
        elif key == model or not any(file.startswith(path + "/") for file in files):
            raise ValueError(f"{name} names an unlisted package item {path}")


def inspect_export(repo: str, root: Path, full: bool) -> dict:
    layout = Layout.read(root)
    names = list(TOKENIZER)
    if TEMPLATE in layout.files or (root / TEMPLATE).is_file():
        names.append(TEMPLATE)
    for package in dict.fromkeys(part.package for part in layout.parts):
        declared = layout.package_files(package)
        if not (root / package).is_dir():
            raise FileNotFoundError(f"missing Core ML package {package}")
        for folder, _, files in (root / package).walk(on_error=_raise):
            for file in files:
                name = (folder / file).relative_to(root).as_posix()
                if name not in layout.files:
                    raise ValueError(f"{name} is not listed in ane.json")
                package_file(root, package, name)
        check_package(root, package, declared)
        names.extend(declared)
    exports.verify(
        root, [*names, *layout.files] if full else names, layout.files, allow_empty=True
    )
    result = {
        "format": 1,
        "kind": "causal-lm",
        "source": layout.source,
        "revision": layout.revision,
        "parts": len(layout.parts),
        "context": layout.context,
        "block": layout.block,
        "partial_prefill": layout.partial_prefill,
        "state": True,
        "state_bytes": None,  # Known after Core ML reads the function descriptions.
        "mask": layout.mask,
        "compute_units": COMPUTE_UNITS,
        "token_selection": "CPU argmax of FP16 logits"
        if layout.cpu_argmax()
        else "program token",
    }
    if layout.cache_block is not None:
        result["cache_block"] = layout.cache_block
    return result


def _raise(error: OSError) -> None:
    raise error


def _cache_root() -> Path:
    override = os.environ.get("XYLO_NPU_ANE_CACHE")
    base = (
        Path(override).expanduser()
        if override
        else Path.home() / "Library/Caches/xylo-npu/ane"
    )
    return base.absolute() / f"{platform.machine()}-{platform.mac_ver()[0]}"


def compiled_layout(path: Path) -> bool:
    if path.suffix != ".mlmodelc" or path.is_symlink() or not path.is_dir():
        return False
    try:
        for name in ("coremldata.bin", "model.mil"):
            entry = path / name
            if entry.is_symlink() or not entry.is_file() or not entry.stat().st_size:
                return False
        return all(
            not (directory / name).is_symlink()
            for directory, dirs, files in path.walk(on_error=_raise)
            for name in (*dirs, *files)
        )
    except FileNotFoundError:
        return False  # A concurrent publisher replaced the stale directory.


@dataclass(frozen=True)
class CompiledPackage:
    path: Path
    cached_identity: tuple[int, int, int] | None = None


def _identity(path: Path) -> tuple[int, int, int]:
    stat = path.lstat()
    return stat.st_dev, stat.st_ino, stat.st_ctime_ns


def _cache_hit(path: Path) -> CompiledPackage | None:
    try:
        identity = _identity(path)
        if compiled_layout(path) and _identity(path) == identity:
            return CompiledPackage(path, identity)
    except FileNotFoundError:
        pass
    return None


@contextmanager
def _cache_lock(cache: Path):
    import fcntl

    lock = os.open(cache, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield
    finally:
        os.close(lock)


def _discard_cached(entry: CompiledPackage) -> None:
    try:
        # Keep any replacement another process has already published.
        if _identity(entry.path) == entry.cached_identity:
            with TemporaryDirectory(prefix=".discard-", dir=entry.path.parent) as stage:
                entry.path.rename(Path(stage) / entry.path.name)
    except FileNotFoundError:
        pass


def cached_package(
    root: Path,
    layout: Layout,
    package: str,
    cache: Path,
    compile_package: Callable[[Path], Path],
    *,
    cache_locked: bool = False,
) -> CompiledPackage:
    files = layout.package_files(package)
    check_package(root, package, files)
    prefix = len(package) + 1
    # Relative paths and content digests let matching packages share a cache entry.
    contents = [(name[prefix:], *layout.files[name]) for name in files]
    digest = hashlib.sha256(
        json.dumps(contents, separators=(",", ":")).encode()
    ).hexdigest()
    final = cache / f"{digest}.mlmodelc"

    if hit := _cache_hit(final):
        return hit
    cache.mkdir(parents=True, exist_ok=True)
    if not cache_locked:
        # Wait for a repair already in progress before starting a new build.
        with _cache_lock(cache):
            if hit := _cache_hit(final):
                return hit
    with TemporaryDirectory(prefix=".compile-", dir=cache) as stage:
        stage = Path(stage)
        source = stage / "source"
        output = stage / "compiled"
        output.mkdir()
        result = output / "result.mlmodelc"
        # Stage regular files so the compiler also accepts Hub snapshots with blob symlinks.
        for name in files:
            dest = source / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            artifact = package_file(root, package, name)
            size = layout.files[name][1]
            with artifact.open("rb") as reader, dest.open("xb") as writer:
                if os.fstat(reader.fileno()).st_size != size:
                    raise ValueError(f"{name} has the wrong size")
                remaining = size
                while chunk := reader.read(min(2**20, remaining + 1)):
                    if len(chunk) > remaining:
                        raise ValueError(f"{name} has the wrong size")
                    writer.write(chunk)
                    remaining -= len(chunk)
            if remaining:
                raise ValueError(f"{name} has the wrong size")
        exports.verify(source, files, layout.files, allow_empty=True)
        check_package(source, package, files)
        compiled = compile_package(source / package)
        try:
            if not compiled_layout(compiled):
                raise RuntimeError("Core ML did not produce a compiled package")
            shutil.move(compiled, result)
        finally:
            if compiled.is_dir() and not compiled.is_symlink():
                shutil.rmtree(compiled)
        with nullcontext() if cache_locked else _cache_lock(cache):
            if hit := _cache_hit(final):
                return hit
            if final.exists() or final.is_symlink():
                final.rename(output / "stale.mlmodelc")
            result.rename(final)
    return CompiledPackage(final)


class AneMock(MockSession):
    def __init__(self):
        super().__init__("ane")

    def load_artifact(self, repo: str) -> None:
        pass

    def prefill(self, tokens: list[int], stops: list[int], max_new: int) -> int:
        return self.begin([*REPLY.encode(), EOS][:max_new], stops, max_new)


class AneModel:
    reusable = True
    kept = False

    def __init__(self, root: Path, device: str):
        self.root, self.id = root, device
        self.layout = Layout.read(root)
        self.text, self.native = None, None

    def device(self) -> tuple[str, str]:
        return "ane", self.id

    def health(self) -> bool:
        return self.id == "mock:0" or _core.ane_available()

    def placement(self) -> str:
        return "mock" if self.id == "mock:0" else "hybrid"

    def memory_budget(self, repo: str) -> Budget:
        if self.id == "mock:0":
            return Budget(1, 0, 0, 1)  # Scripted fixture budget.
        if self.native is not None:
            return Budget(*self.native.memory_budget(repo))
        return Budget(
            min(_core.ane_physical_memory(), MAX_ACCOUNTED_BYTES),
            self.layout.weights(),
            0,
            self.layout.workspace(),
        )

    def prepare_to_keep(self) -> None:
        self.kept = True

    def load_artifact(self, repo: str) -> None:
        if self.text is not None:
            return
        if self.id == DEVICE:
            if reason := unavailable_reason("device"):
                raise RuntimeError(reason)
            budget = self.memory_budget(repo)
            if sum(budget[1:]) > budget.available:
                raise _core.BudgetError(
                    f"Core ML export exceeds the memory budget in bytes ({budget})"
                )
            native, plans = self._load_native(repo, budget)
            text = ExportText(self.root)
            self.native = native
            if self.kept and self.layout.cache_block is not None:
                native.prepare_ahead()
            print(
                f"ane memory budget (bytes) {json.dumps(self.memory_budget(repo)._asdict())}",
                file=sys.stderr,
            )
            if plans:
                print(
                    f"ane Core ML plan ({COMPUTE_UNITS}) {json.dumps(plans)}",
                    file=sys.stderr,
                )
            if self.layout.cpu_argmax():
                print(
                    "ane selects tokens on the CPU from FP16 logits.", file=sys.stderr
                )
        else:
            text = ExportText(self.root)
        self.text = text

    def _load_native(self, repo: str, budget: Budget):
        cache = _cache_root()

        def compile_part(package, *, cache_locked=False):
            return cached_package(
                self.root,
                self.layout,
                package,
                cache,
                _core.ane_compile_package,
                cache_locked=cache_locked,
            )

        entries = {
            package: compile_part(package)
            for package in dict.fromkeys(part.package for part in self.layout.parts)
        }
        retried = set()
        while True:
            parts = [
                (
                    entries[part.package].path,
                    part.input,
                    part.output,
                    part.functions,
                    part.state,
                )
                for part in self.layout.parts
            ]
            options = (
                {}
                if self.layout.cache_block is None
                else {
                    "cache_block": self.layout.cache_block,
                    "windows": [part.windows for part in self.layout.parts],
                    "state_factories": [
                        part.state_factory for part in self.layout.parts
                    ],
                }
            )
            native = _core.Ane(
                parts,
                self.layout.context,
                self.layout.block,
                tuple(budget),
                self.layout.mask,
                self.layout.rope,
                partial_prefill=self.layout.partial_prefill,
                **options,
            )
            try:
                return native, native.load_artifact(repo)
            except _core.AneCompiledLoadError as error:
                failed = error.compiled_path
                package = next(
                    (name for name, entry in entries.items() if entry.path == failed),
                    None,
                )
                if (
                    package is None
                    or failed in retried
                    or entries[package].cached_identity is None
                ):
                    raise

                retried.add(failed)
                native.close()
                try:
                    with _cache_lock(cache):
                        _discard_cached(entries[package])
                        rebuilt = compile_part(package, cache_locked=True)
                except OSError as failure:
                    if failure.errno not in (errno.EACCES, errno.EPERM, errno.EROFS):
                        raise
                    error.add_note(f"Could not replace the cached package: {failure}")
                    raise error from failure
            for name, entry in entries.items():
                if entry.path == failed:
                    entries[name] = rebuilt

    def prepare(self, messages: Messages) -> Prompt:
        return Prompt(
            self.text.prompt(messages), list(self.layout.eos), self.layout.context
        )

    def generate(
        self,
        tokens: list[int],
        stops: list[int],
        max_new: int,
        emit: Callable[[int], None],
    ) -> list[int]:
        self.text.begin()
        if self.native is not None:
            tokenizer = self.text.tokenizer
            for stop in stops:
                if tokenizer.id_to_token(stop) is None:
                    raise RuntimeError(
                        f"Core ML stop ID {stop} is missing from the tokenizer"
                    )

            def checked_emit(token: int) -> None:
                if tokenizer.id_to_token(token) is None:
                    raise RuntimeError(
                        f"Core ML output ID {token} is missing from the tokenizer"
                    )
                emit(token)

            return self.native.generate(tokens, stops, max_new, checked_emit)
        script = self.text.encode(REPLY) + stops[:1]
        if not script:
            raise ValueError("the export's tokenizer produced no mock reply tokens")
        ids = []
        for _, token in zip(range(max_new), chain(script, repeat(script[-1]))):
            ids.append(token)
            if token in stops:
                break
            emit(token)
        return ids

    def decode_text(self, token: int) -> str:
        return self.text.step(token)

    def flush_text(self) -> str:
        return self.text.flush()

    def close(self) -> None:
        if self.native is not None:
            self.native.close()
            self.native = None
        self.text = None


def unavailable_reason(mode: Mode) -> str | None:
    if mode == "mock":
        return None
    if mode == "sim":
        return "ane has no simulator."
    if sys.platform != "darwin":
        return "The native ane backend is built only for macOS 15 or later."
    if not hasattr(_core, "Ane"):
        return "Build xyloNPU with the ane feature to use Core ML."
    return _core.ane_unavailable_reason()


def fetch_files(
    repo: str,
    names: Sequence[str] | None,
    revision: str | None,
    local_dir: Path | None,
) -> Path:
    path = exports.fetch_file(repo, MANIFEST, revision=revision)
    root = path.parent
    revision = root.name
    files = (
        tuple(map(exports.relative, names)) if names else tuple(Layout.read(root).files)
    )
    if local_dir is not None:
        path = exports.fetch_file(
            repo, MANIFEST, revision=revision, local_dir=local_dir
        )
    for name in dict.fromkeys(files):
        if name != MANIFEST:
            exports.fetch_file(repo, name, revision=revision, local_dir=local_dir)
    return path.parent


def plugin() -> Plugin:
    def inventory(repo: str, mode: Mode, local: Path | None):
        if mode == "mock":
            return ("mock:0",)
        return () if unavailable_reason(mode) else (DEVICE,)

    def session(repo: str, device: str, local: Path | None):
        if local is not None:
            return AneModel(local, device)
        if device == "mock:0":
            return AneMock()
        raise FileNotFoundError(f"fetch {repo} or pass --path to its Core ML export")

    return Plugin(
        "ane",
        inventory,
        session,
        files=FILES,
        inspect_export=inspect_export,
        fetch_manifest=(MANIFEST,),
        unavailable_reason=unavailable_reason,
        npu_work="operations assigned to the Neural Engine by Core ML",
        host_work="tokenization, input preparation and operations assigned to the CPU by Core ML",
        fetch_files=fetch_files,
    )
