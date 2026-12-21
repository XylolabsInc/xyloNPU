# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

"""One host entry point for the CLI, HTTP handler and Python clients."""

from collections.abc import Callable, Iterable, Mapping
from contextlib import closing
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
    file; other repos are looked up in the Hub cache, never downloaded."""

    def __init__(
        self,
        *,
        mode: Mode = "device",
        plugins: Iterable[Plugin] | None = None,
        exports: Mapping[str, str | Path] | None = None,
    ):
        if mode not in MODES:
            raise ValueError("mode must be mock, sim or device")
        self.mode = mode
        self._lock = Lock()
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
            backends.append(
                {"backend": name, "suffixes": keys, "devices": list(devices)}
            )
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
        return route, local, result

    def _check(self, repo: str, *, require_device: bool):
        route, local, result = self._route(repo, inspect_only=not require_device)
        if route is not None:
            plugin = self._plugins[route.backend]
            # Session construction is metadata-only. No weight load or worker launch.
            with closing(plugin.session(repo, route.device, local)) as session:
                budget = Budget(*route.preflight(session, self.mode))
            result.update(device=route.device, budget=budget._asdict())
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
        max_new: int = 64,
        stream: Callable[[str], None] | None = None,
    ) -> Completion:
        if type(max_new) is not int or not 1 <= max_new <= 2**32 - 1:
            raise ValueError("max_new must be a positive 32-bit integer")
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

        parts = []
        with self._lock:
            route, local, _ = self._route(repo)
            plugin = self._plugins[route.backend]
            with closing(plugin.session(repo, route.device, local)) as session:

                def emit(token: int) -> None:
                    text = session.decode_text(token)
                    if text:
                        parts.append(text)
                        if stream is not None:
                            stream(text)

                reason, inputs, outputs = route.generate(
                    session,
                    self.mode,
                    max_new,
                    lambda: session.prepare(messages),
                    emit,
                )
        return Completion("".join(parts), route.backend, reason, inputs, outputs)
