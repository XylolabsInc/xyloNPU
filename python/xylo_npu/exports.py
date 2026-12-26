# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

"""Find a local export, or download one on request. Nothing here runs a repo's code."""

import hashlib
import json
import os
import re
from collections.abc import Iterable
from pathlib import Path

from .api import Files


def _hub():
    # The Hub client reads this when it is imported.
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    try:
        import huggingface_hub
    except ImportError:
        return None
    return huggingface_hub


def cached(repo: str, files: Files) -> Path | None:
    """The cached snapshot of `repo`, without network access, or None. Without a cached
    `main` ref, as after a download pinned to a commit, a single snapshot is used."""
    hub = _hub()
    if hub is None:
        return None
    from huggingface_hub import constants
    from huggingface_hub.errors import LocalEntryNotFoundError

    try:
        path = hub.snapshot_download(
            repo,
            allow_patterns=list(files.allow),
            ignore_patterns=list(files.ignore) or None,
            local_files_only=True,
        )
        return Path(path)
    except FileNotFoundError, ValueError, LocalEntryNotFoundError:
        pass
    folder = Path(constants.HF_HUB_CACHE) / ("models--" + repo.replace("/", "--"))
    snapshots = folder / "snapshots"
    found = [p for p in snapshots.iterdir() if p.is_dir()] if snapshots.is_dir() else []
    return found[0] if len(found) == 1 else None


def fetch(
    repo: str,
    files: Files,
    *,
    revision: str | None = None,
    local_dir: Path | None = None,
) -> Path:
    """Download only the files that match `files` with `snapshot_download`."""
    hub = _hub()
    if hub is None:
        raise RuntimeError("fetching needs the huggingface_hub package")
    return Path(
        hub.snapshot_download(
            repo,
            revision=revision,
            local_dir=local_dir,
            allow_patterns=list(files.allow),
            ignore_patterns=list(files.ignore) or None,
        )
    )


def fetch_file(
    repo: str,
    name: str,
    *,
    revision: str | None = None,
    local_dir: Path | None = None,
) -> Path:
    """Download one literal Hub path and preserve its snapshot path."""
    hub = _hub()
    if hub is None:
        raise RuntimeError("fetching needs the huggingface_hub package")
    return Path(
        hub.hf_hub_download(
            repo, relative(name), revision=revision, local_dir=local_dir
        )
    )


def relative(name: str) -> str:
    """Require one canonical, portable, snapshot-relative path."""
    if (
        not isinstance(name, str)
        or "\\" in name
        or ":" in name
        or "\0" in name
        or any(part in ("", ".", "..") for part in name.split("/"))
    ):
        raise ValueError(f"invalid export path {name!r}")
    return name


def artifact(root: Path, name: str) -> Path:
    path = root / relative(name)
    target = path.resolve()
    root = root.resolve()
    if not target.is_relative_to(root):
        # Hub snapshots link individual files into this repository's sibling blob store.
        snapshot = next(
            (p for p in (root, *root.parents) if p.parent.name == "snapshots"), None
        )
        if not (
            snapshot
            and snapshot.parent.parent.name.startswith("models--")
            and target.parent == snapshot.parent.parent / "blobs"
            and path.is_symlink()
        ):
            raise ValueError(f"{name} points outside the export")
    if not target.is_file():
        raise FileNotFoundError(f"missing artifact {path}")
    return target


def read_object(root: Path, name: str) -> dict:
    try:
        data = json.loads(artifact(root, name).read_text(encoding="utf-8"))
    except (ValueError, RecursionError) as exc:
        raise ValueError(f"invalid {name}: {exc}") from exc
    if not isinstance(data, dict):
        raise TypeError(f"{name} must contain a JSON object")
    return data


type Digests = dict[str, tuple[str, int | None]]


def digests(
    root: Path, repo: str | None = None, *, json_name: str = "MANIFEST.json"
) -> Digests:
    """Read the two checksum formats used by published exports."""
    table = {}

    def add(name, sha, size=None):
        name = relative(name)
        if name in table:
            raise ValueError(f"duplicate manifest entry for {name}")
        if not isinstance(sha, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", sha):
            raise ValueError(f"invalid SHA-256 for {name}")
        if size is not None and (type(size) is not int or size < 0):
            raise ValueError(f"invalid size for {name}")
        table[name] = (sha.lower(), size)

    # On a case-insensitive filesystem QNN's manifest.json is also visible
    # as MANIFEST.json. Only the latter is a checksum table.
    if any(path.name == json_name for path in root.iterdir()):
        manifest = read_object(root, json_name)
        expected = manifest.get("repo", manifest.get("repo_id", repo))
        if repo and expected != repo:
            raise ValueError(f"{json_name} is for {expected}, expected {repo}")
        # Some stand-alone graph exports use artifacts/filename/bytes.
        collection, path_key, size_key = ("files", "path", "size")
        if "files" not in manifest and "artifacts" in manifest:
            collection, path_key, size_key = ("artifacts", "filename", "bytes")
        files = manifest.get(collection)
        if not isinstance(files, list) or not files:
            raise ValueError(f"{json_name} needs a nonempty {collection} array")
        for item in files:
            if not isinstance(item, dict) or type(item.get(size_key)) is not int:
                raise ValueError(
                    f"{json_name} needs {path_key}, {size_key} and sha256 per file"
                )
            add(item.get(path_key), item.get("sha256"), item[size_key])
    else:
        for line in artifact(root, "MANIFEST").read_text().splitlines():
            match line.split():
                case [sha, name]:
                    add(name, sha)
                case [sha, size, name] if size.isascii() and size.isdigit():
                    add(name, sha, int(size))
                case []:
                    continue
                case _:
                    raise ValueError(f"unreadable MANIFEST line: {line!r}")
    if not table:
        raise ValueError(f"empty export manifest in {root}")
    return table


def verify(
    root: Path,
    paths: Iterable[str],
    table: Digests | None = None,
    *,
    allow_empty: bool = False,
) -> None:
    """Stream checksums over selected files only, once per path."""
    if table is None:
        table = digests(root)
    for rel in dict.fromkeys(paths):
        if rel not in table:
            raise ValueError(f"{rel} is not listed in the export's manifest")
        sha, size = table[rel]
        path = artifact(root, rel)
        actual = path.stat().st_size
        if size is not None and actual != size:
            raise ValueError(
                f"{rel} has the wrong size ({actual} bytes, expected {size})"
            )
        if not actual and not allow_empty:
            raise ValueError(f"empty artifact {rel}")
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != sha:
                raise ValueError(f"{rel} does not match its SHA-256")
