# Copyright 2026 The aisan developers
# SPDX-License-Identifier: MIT

"""Define the interface between boxes and credential-aware backends.

A backend provides one route out of the box. Isolated mode serves a host UNIX
socket through an in-box relay. Supported shared-network backends instead serve
authenticated TCP on host loopback and issue a per-box port and token. Upstream
credentials remain in the host process.

Each backend defines its box-facing port and environment, preflight credential
check, host service, and credential paths that mount policy must hide. Backends
may also report a mint failure for structured fallback decisions. This avoids
matching third-party error text such as "code = Unauthenticated."
"""

from __future__ import annotations

import abc
import re
import secrets
import sys
from collections.abc import AsyncIterator, Iterable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

from ..sandbox import BindSpec, paths_overlap
from ..statedir import StateLease, read_sealed_text, write_sealed
from ..upstream import DIRECT, Transport


class PreflightError(RuntimeError):
    """A credential failure with the command needed to fix it."""

    def __init__(self, backend: str, reason: str, fix: str) -> None:
        super().__init__(f"{backend}: {reason}\n  fix: {fix}")
        self.backend = backend
        self.reason = reason
        self.fix = fix


# A self-describing placeholder that stops clients from searching for real
# credentials. Each backend chooses the appropriate environment variable.
#
# Shared mode keeps the last 20 characters as a Claude-compatible suffix on a
# random token. The proxy compares the full value.
PLACEHOLDER_KEY = "aisan-placeholder-not-a-credential"
SHARED_PORT_MARKER = "(assigned at launch)"
SHARED_TOKEN_MARKER = "<per-box proxy token>"  # noqa: S105 - descriptive marker
_NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}\Z")

# ``sockaddr_un.sun_path`` holds 104 bytes on Darwin and 108 on Linux,
# including the terminating NUL.
_SUN_PATH_BYTES = 103 if sys.platform == "darwin" else 107


@dataclass(frozen=True)
class BackendActivation:
    """A backend endpoint and client environment for one box activation."""

    port: int
    client_env: dict[str, str]


_PROXY_TOKEN_NAME = "proxy-token"  # noqa: S105 -- a file name


def shared_proxy_token() -> str:
    """Create a proxy token with Claude Code's accepted key suffix."""
    return secrets.token_urlsafe(32) + PLACEHOLDER_KEY[-20:]


class Backend(abc.ABC):
    """One host-side egress service and its box-facing configuration."""

    #: Stable identifier used in the socket filename and manifest.
    name: str
    #: The in-box loopback port. Fixed per backend; see the module docstring.
    port: int
    #: Host paths containing this backend's credentials. Box mount checks keep
    #: every path unreadable inside the sandbox. Empty for in-memory credentials.
    #:
    #: A store may contain credentials for other routes, as OpenCode auth.json
    #: does, so checks protect the complete path.
    credentials: tuple[Path, ...] = ()
    #: Whether this backend implements the authenticated host-loopback path.
    supports_shared_net: bool = False
    #: Whether boxed clients can dial `socket_path` directly without TCP relays.
    supports_direct_unix_socket: bool = False
    #: Whether this backend serves `git fetch` (needs writable `.git/objects/pack`).
    allows_git_fetch: bool = False
    #: How the host service reaches its upstream.
    transport: Transport = DIRECT
    #: Set by a `Box` whose state directory concurrent sessions share.
    lease: StateLease | None = None

    def client_file(self, runtime_dir: Path, name: str) -> Path:
        """Return the source of a file published at a fixed client path.

        Sessions sharing a state directory publish one file between them.
        """
        return (runtime_dir if self.lease is None else self.lease.links) / name

    def proxy_token(self) -> tuple[str, bool]:
        """Return the `serve_shared` client token and whether it is new.

        A client file can hold one token, so sessions sharing a state
        directory share the token of the first. Call inside
        `StateLease.exclusive`.
        """
        if self.lease is None:
            return shared_proxy_token(), True
        path = self.lease.links / _PROXY_TOKEN_NAME
        token = read_sealed_text(path)
        if token:
            return token, False
        token = shared_proxy_token()
        write_sealed(path, token)
        return token, True

    def socket_path(self, runtime_dir: Path) -> Path:
        """Return this backend's socket path in the runtime directory.

        Deriving the filename from the validated backend name keeps the service
        and manifest aligned. Check the full encoded path against the platform's
        ``AF_UNIX`` ``sun_path`` limit after combining the configurable root and
        backend name.
        """
        if not isinstance(self.name, str) or _NAME_RE.fullmatch(self.name) is None:
            raise ValueError(
                f"backend name {self.name!r} is not a safe socket-file component"
            )
        path = runtime_dir / f"{self.name}.sock"
        # The configurable private root and backend name are bounded separately,
        # so check their combined byte length here. On Darwin, boxed clients and
        # Seatbelt canonicalize `/tmp/...` to `/private/tmp/...` (+8 bytes).
        raw_len = len(str(path).encode())
        effective_len = raw_len
        if sys.platform == "darwin" and path.is_absolute() and ".." not in path.parts:
            from ..seatbelt import seatbelt_lexpath

            effective_len = max(raw_len, len(seatbelt_lexpath(path).encode()))
        if effective_len > _SUN_PATH_BYTES:
            raise ValueError(
                f"socket path is too long for AF_UNIX "
                f"({effective_len} bytes, limit {_SUN_PATH_BYTES}): "
                f"{path}. Shorten the private root or the backend name."
            )
        return path

    def client_env(self) -> dict[str, str]:
        """Return client environment variables for the isolated relay.

        The launcher configures relays from the manifest. These variables use the
        client application's vocabulary to point it at the fixed loopback port.
        """
        return {}

    def git_config(self) -> tuple[tuple[str, str], ...]:
        """Return Git configuration entries for the isolated box.

        ``Box`` numbers these after the preset's own ``GIT_CONFIG_*`` entries.
        Setting those variables in ``client_env`` would replace the preset's.
        """
        return ()

    def direct_unix_client_env(self, runtime_dir: Path) -> dict[str, str]:
        """Return client environment variables when dialing `socket_path` directly."""
        return self.client_env()

    def cleanup_prepared(self, runtime_dir: Path) -> None:
        """Remove any auxiliary files `prepare` wrote into `runtime_dir`."""
        return

    def shared_client_env_description(self) -> dict[str, str]:
        """Return stable markers for shared-network ``explain`` output."""
        raise NotImplementedError(f"{self.name} does not support shared networking")

    def policy_summary(self) -> str | None:
        """Return an optional one-line policy summary for ``explain`` output."""
        return None

    def box_binds(
        self, runtime_dir: Path, *, platform: str | None = None
    ) -> list[BindSpec]:
        """Return extra mounts needed by the boxed client."""
        return []

    def prepare(self, runtime_dir: Path) -> None:
        """Create bind sources before bubblewrap resolves the mount list."""

    async def preflight(self) -> None:
        """Raise ``PreflightError`` if credentials aren't available now.

        Backends that mint credentials override this so interactive fixes remain
        possible before the box takes over the terminal.
        """

    @property
    def refused(self) -> Exception | None:
        """Return a mint failure recorded during this box, if any."""
        return None

    @abc.abstractmethod
    @asynccontextmanager
    async def serve(
        self, runtime_dir: Path, *, platform: str | None = None
    ) -> AsyncIterator[None]:
        """Run the isolated host service for the duration of the context.

        Fail startup if the backend can't listen, since every dependent request
        would otherwise fail later.
        """
        raise NotImplementedError
        yield  # pragma: no cover - keep the abstract method an async generator

    @asynccontextmanager
    async def serve_shared(
        self, runtime_dir: Path, *, isolated: bool = False
    ) -> AsyncIterator[BackendActivation]:
        """Run an authenticated host-loopback service for one activation.

        ``isolated`` is True when a platform without network namespaces uses
        authenticated host-loopback TCP while Seatbelt denies general network
        access. Backends that widen request policy under ``--net`` keep their
        strict isolated policy when ``isolated`` is True.
        """
        raise NotImplementedError(f"{self.name} does not support shared networking")
        yield  # pragma: no cover - keep the method an async generator


@dataclass(frozen=True)
class EgressProfile:
    """Describe the resources contributed by one named egress profile.

    Backends provide credential-aware host services. ``binds`` supports direct
    routes that expose a credential mount instead. ``env`` carries what such a
    direct route needs in order to be used: a mounted credential store does
    nothing until the client is told to read it, and the box starts from a
    cleared environment. ``notice`` explains boundary changes when the launcher
    applies the profile.
    """

    backends: tuple[Backend, ...] = ()
    binds: tuple[BindSpec, ...] = ()
    env: tuple[tuple[str, str], ...] = ()
    notice: str = ""

    def __bool__(self) -> bool:
        return bool(self.backends or self.binds)


def credential_exposure(
    binds: tuple[BindSpec, ...], backends: tuple[Backend, ...]
) -> tuple[Path, Backend, Path] | None:
    """Find a bind source that overlaps a backend credential path.

    Ancestor and descendant mounts both count as exposure. This check rejects
    explicit user bind entries even when a later mount would hide them; the
    resolved sandbox performs a separate final visibility check.
    """
    for spec in binds:
        src = getattr(spec, "path", None) or getattr(spec, "src", None)
        if src is None:
            continue
        for backend in backends:
            hit = credential_overlap((src,), backend.credentials)
            if hit is not None:
                return src, backend, hit[1]
    return None


def credential_overlap(
    sources: Iterable[Path], credentials: Iterable[Path]
) -> tuple[Path, Path] | None:
    """Find the first overlapping source and credential paths."""
    for src in sources:
        for cred in credentials:
            if paths_overlap(src, cred):
                return src, cred
    return None
