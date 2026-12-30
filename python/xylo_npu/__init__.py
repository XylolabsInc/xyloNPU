# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

"""One host entry point for the CLI, HTTP handler and Python clients."""

from collections.abc import Callable, Iterable, Mapping
from contextlib import closing, nullcontext
from dataclasses import dataclass
from importlib.metadata import distribution, entry_points
from pathlib import Path
from threading import Lock

from . import exports
from ._core import FEATURES, Catalog, Route
from .api import MODES, Budget, Messages, Mode, Plugin

GROUP = "xylo_npu.backends.v1"
__all__ = ["FEATURES", "GROUP", "Completion", "Runtime", "installed"]


@dataclass(frozen=True)
class Completion:
    text: str
    backend: str
    finish_reason: str
    prompt_tokens: int
    completion_tokens: int
    placement: str
    # Every selected ID, a final stop ID included.
    token_ids: list[int]


def installed(mode: Mode) -> Iterable[Plugin]:
    # Mock runs never import a third-party distribution, even if it is installed.
    entries = (
        distribution("xylo-npu").entry_points.select(group=GROUP)
        if mode == "mock"
        else entry_points(group=GROUP)
    )
    for entry in entries:
        plugin = entry.load()()
        if not isinstance(plugin, Plugin) or plugin.name != entry.name:
            raise RuntimeError(f"invalid backend registration for {entry.name}")
        yield plugin


class Runtime:
    """`mode` selects scripted fixtures (`mock`), a vendor runtime's host simulator (`sim`)
    or an accelerator (`device`). `exports` maps a repo ID to a local export directory or
    file; other repos are looked up in the Hub cache, never downloaded.

    With `keep_loaded`, a model that can be reused stays on its device after a chat, until
    another model is used, a run fails or `close` is called. Make every call from one
    thread: the native sessions belong to the thread that opened them."""

    def __init__(
        self,
        *,
        mode: Mode = "device",
        plugins: Iterable[Plugin] | None = None,
        exports: Mapping[str, str | Path] | None = None,
        keep_loaded: bool = False,
    ):
        if mode not in MODES:
            raise ValueError("mode must be mock, sim or device")
        self.mode = mode
        self._lock = Lock()
        self._keep = keep_loaded
        self._held = None
        self._catalog = Catalog()
        self._plugins = {}
        self._exports = {repo: Path(path) for repo, path in (exports or {}).items()}
        for plugin in installed(mode) if plugins is None else plugins:
            if plugin.name in self._plugins:
                raise ValueError(f"duplicate backend {plugin.name}")
            for suffix in plugin.suffixes:
                self._catalog.register(suffix, plugin.name)
            self._plugins[plugin.name] = plugin

    def plugin(self, repo: str) -> Plugin:
        name = self._catalog.backend(repo)
        if name not in self._plugins:
            raise RuntimeError(f"{name} plugin is not installed")
        return self._plugins[name]

    def local(self, repo: str) -> Path | None:
        """The export an adapter will read for `repo`, if one is present."""
        plugin = self.plugin(repo)
        if repo in self._exports:
            path = self._exports[repo].expanduser()
            if not path.exists():
                raise FileNotFoundError(f"no local export at {path}")
            # Keep the filename of a Hub snapshot symlink, not its blob hash.
            return path.absolute()
        return None if plugin.files is None else exports.cached(repo, plugin.files)

    def inventory(self) -> dict:
        """List installed plugins and their inventory for an uncached fixture."""
        suffixes = self._catalog.suffixes()
        backends = []
        for name, plugin in sorted(self._plugins.items()):
            keys = [s for s, target in suffixes.items() if target == name]
            devices = (
                plugin.inventory("fixture/tiny" + keys[0], self.mode, None)
                if keys
                else ()
            )
            row = {"backend": name, "suffixes": keys, "devices": list(devices)}
            if (
                not devices
                and plugin.unavailable_reason
                and (reason := plugin.unavailable_reason(self.mode))
            ):
                row["reason"] = reason
            backends.append(row)
        return {"mode": self.mode, "features": list(FEATURES), "backends": backends}

    def _route(self, repo: str, *, inspect_only: bool = False):
        plugin = self.plugin(repo)
        local = self.local(repo)
        # Verify before opening the native archive, planning graphs or spawning
        # a worker. A local export can never silently become a built-in fixture.
        artifact = None
        if local is not None and plugin.inspect_export:
            artifact = plugin.inspect_export(repo, local, inspect_only)
        devices = [d for d in plugin.inventory(repo, self.mode, local) if d.strip()]
        reason = (
            plugin.unavailable_reason(self.mode)
            if not devices and plugin.unavailable_reason
            else None
        )
        if reason and not inspect_only:
            raise RuntimeError(
                f"no available {plugin.name} device for {repo}. {reason}"
            )
        route = None
        if devices or not inspect_only:
            route = self._catalog.resolve(repo, [(plugin.name, d) for d in devices])
        result = {
            "repo": repo,
            "mode": self.mode,
            "backend": plugin.name,
            "devices": devices,
            "device": None,
            "path": str(local) if local else None,
        }
        if artifact is not None:
            result["artifact"] = artifact
        if reason:
            result["reason"] = reason
        return route, local, result

    def _check(self, repo: str, *, require_device: bool):
        route, local, result = self._route(repo, inspect_only=not require_device)
        if route is not None:
            plugin = self._plugins[route.backend]
            # Session construction is metadata-only. No weight load or worker launch.
            with closing(plugin.session(repo, route.device, local)) as session:
                budget = Budget(*route.preflight(session, self.mode))
                placement = session.placement()
            result.update(
                device=route.device, placement=placement, budget=budget._asdict()
            )
            if placement == "hybrid":
                result.update(npu=plugin.npu_work, host=plugin.host_work)
        return route, result

    def inspect(self, repo: str, *, require_device: bool = False) -> dict:
        """Inspect a full local export even when no device can serve it."""
        return self._check(repo, require_device=require_device)[1]

    def resolve(self, repo: str) -> Route:
        return self._check(repo, require_device=True)[0]

    def chat(
        self,
        repo: str,
        messages: Messages,
        *,
        image: str | Path | bytes | None = None,
        audio: str | Path | bytes | None = None,
        max_new: int | None = None,
        stream: Callable[[str], None] | None = None,
    ) -> Completion:
        """Generate text with optional image or WAV input as a path or bytes."""
        if max_new is not None and (
            type(max_new) is not int or not 1 <= max_new <= 2**32 - 1
        ):
            raise ValueError("max_new must be a positive 32-bit integer")
        if image is not None and audio is not None:
            raise ValueError("supply one image or one audio file")
        if (
            not isinstance(messages, list)
            or not messages
            or any(
                not isinstance(m, dict)
                or set(m) != {"role", "content"}
                or m["role"] not in ("system", "user", "assistant")
                or not isinstance(m["content"], str)
                for m in messages
            )
        ):
            raise ValueError(
                "expected text messages with system, user or assistant roles"
            )

        with self._lock:
            route, session = self._open(repo)
            keep = False
            # Errors from the request side: preparing the prompt or delivering the text.
            raised = []
            loaded = False

            def original(call, *args):
                try:
                    return call(*args)
                except Exception as error:
                    raised.append(error)
                    raise

            parts = []

            def emit(token: int) -> None:
                text = session.decode_text(token)
                if text:
                    parts.append(text)
                    if stream is not None:
                        stream(text)

            def prepare():
                nonlocal loaded
                loaded = True
                return original(session.prepare, messages)

            try:
                request = nullcontext(max_new or 64)
                if image is not None or audio is not None:
                    kind, source = ("image", image) if image is not None else ("audio", audio)
                    media_input = getattr(session, "media_input", None)
                    if media_input is None:
                        keep = True
                        raise ValueError(f"{route.backend} does not accept {kind} input")
                    request = media_input(kind, source, max_new)
                with request as limit:
                    reason, inputs, ids = route.generate(
                        session,
                        self.mode,
                        limit,
                        prepare,
                        lambda token: original(emit, token),
                    )
                keep = True
                placement = session.placement()
                flush = getattr(session, "flush_text", None)
                tail = flush() if flush else ""
                if tail:
                    parts.append(tail)
                    if stream is not None:
                        stream(tail)
            except Exception as error:
                # A refused request or a reader that left does not disturb the loaded model.
                keep = (
                    keep or bool(raised) or (loaded and isinstance(error, ValueError))
                )
                raise
            except BaseException as error:
                # A Rust panic is no `Exception`, but it must not end a server.
                if type(error).__module__ == "pyo3_runtime":
                    raise RuntimeError(f"native backend panicked: {error}") from error
                raise
            finally:
                if keep and self._keep and getattr(session, "reusable", False):
                    self._held = (repo, route, session)
                else:
                    self._held = None
                    session.close()
        return Completion(
            "".join(parts), route.backend, reason, inputs, len(ids), placement, ids
        )

    def _open(self, repo: str):
        """The held session for `repo`, or a new one. A card holds one model at a time."""
        if self._held is not None:
            held, route, session = self._held
            if held == repo:
                return route, session
            self._held = None
            session.close()
        route, local, _ = self._route(repo)
        session = self._plugins[route.backend].session(repo, route.device, local)
        if self._keep and getattr(session, "reusable", False):
            prepare_to_keep = getattr(session, "prepare_to_keep", None)
            if callable(prepare_to_keep):
                prepare_to_keep()
        return route, session

    def close(self) -> None:
        """Release a model kept by `keep_loaded`."""
        with self._lock:
            if self._held is not None:
                session = self._held[2]
                self._held = None
                session.close()
