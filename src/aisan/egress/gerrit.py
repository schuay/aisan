# Copyright 2026 The aisan developers
# SPDX-License-Identifier: MIT

"""Configure Gerrit access through the host-side credential broker.

``aisan.proxy.gerrit`` enforces the exact host, raw-path, and label-only review
policy, attaches the host-minted bearer token, and forwards over HTTPS. The box
never holds a Gerrit token or mounts ``~/.config/chrome_infra`` or ADC files.

Linux isolated boxes only: ``git`` cannot dial AF_UNIX directly and this
backend intentionally does not support shared-net (``--net``) mode.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path

from ..mint import Fetch, gerrit_impersonate_fetch, gerrit_luci_fetch
from ..proxy.gerrit import (
    DEFAULT_GIT_HOSTS,
    DEFAULT_REST_HOSTS,
    DEFAULT_RPM,
    GerritPolicy,
    make_app,
)
from ..proxy.http import RateLimit
from ..proxy.http import serve as serve_proxy
from ..upstream import DIRECT, Transport
from .base import Backend, PreflightError
from .reapi import LUCI_STORE
from .vertex import default_credentials as vertex_credentials

log = logging.getLogger(__name__)

PORT = 8717

# Refresh short-lived tokens five minutes before expiry so a long `git fetch`
# never starts with a nearly expired bearer.
_REFRESH_MARGIN_S = 300

_HOST_LOGIN = "host-login"
_IMPERSONATE_PREFIX = "impersonate:"


class _GerritToken:
    """Mint on demand, cache until close to expiry, and record failures."""

    def __init__(self, fetch: Fetch) -> None:
        self._fetch = fetch
        self._token = ""
        self._expiry = datetime.fromtimestamp(0, UTC)
        self._lock = asyncio.Lock()
        self.refused: Exception | None = None

    def _fresh(self, now: datetime) -> bool:
        return bool(self._token) and (self._expiry - now).total_seconds() >= (
            _REFRESH_MARGIN_S
        )

    async def __call__(self) -> str:
        if self._fresh(datetime.now(UTC)):
            return self._token
        async with self._lock:
            if self._fresh(datetime.now(UTC)):
                return self._token
            try:
                self._token, self._expiry = await self._fetch()
            except Exception as e:
                self.refused = e
                raise
        return self._token


class GerritBackend(Backend):
    """Gerrit REST and read-only git through a host-side forward proxy on ``PORT``."""

    name = "gerrit"
    port = PORT
    supports_shared_net = False
    supports_direct_unix_socket = False
    allows_git_fetch = True

    def __init__(
        self,
        *,
        identity: str = _HOST_LOGIN,
        rest_hosts: tuple[str, ...] = DEFAULT_REST_HOSTS,
        git_hosts: tuple[str, ...] = DEFAULT_GIT_HOSTS,
        labels: Mapping[str, tuple[int, ...]] | None = None,
        rpm: int = DEFAULT_RPM,
        fetch: Fetch | None = None,
        transport: Transport = DIRECT,
        upstream_override: Callable[[str], str] | None = None,
    ) -> None:
        if identity == _HOST_LOGIN:
            default_fetch = gerrit_luci_fetch()
            self._fix = "git-credential-luci login"
            self.credentials = (LUCI_STORE,)
        elif identity.startswith(_IMPERSONATE_PREFIX):
            sa = identity.removeprefix(_IMPERSONATE_PREFIX)
            default_fetch = gerrit_impersonate_fetch(sa)
            self._fix = "gcloud auth application-default login"
            self.credentials = (LUCI_STORE, *vertex_credentials())
        else:
            raise ValueError(
                f"invalid Gerrit identity {identity!r}; expected 'host-login' "
                "or 'impersonate:<service-account-email>'"
            )

        if rpm <= 0:
            raise ValueError(f"Gerrit rpm must be positive, got {rpm}")

        self._identity = identity
        self._policy = GerritPolicy(
            rest_hosts=rest_hosts,
            git_hosts=git_hosts,
            labels=labels,
        )
        self._rpm = rpm
        self.transport = transport
        self._upstream_override = upstream_override
        self._token = _GerritToken(fetch or default_fetch)

    @property
    def policy(self) -> GerritPolicy:
        return self._policy

    def client_env(self) -> dict[str, str]:
        return {"V8_UTILS_GERRIT_BROKER": f"http://127.0.0.1:{self.port}"}

    def policy_summary(self) -> str:
        return f"identity={self._identity} {self._policy.describe()} rpm={self._rpm}"

    @property
    def refused(self) -> Exception | None:
        return self._token.refused

    async def preflight(self) -> None:
        try:
            await self._token()
        except Exception as e:
            raise PreflightError(
                self.name,
                f"cannot mint a Gerrit token ({self._identity}): {e}",
                self._fix,
            ) from e

    @asynccontextmanager
    async def serve(
        self, runtime_dir: Path, *, platform: str | None = None
    ) -> AsyncIterator[None]:
        del platform
        sock = self.socket_path(runtime_dir)
        sock.unlink(missing_ok=True)
        app = make_app(
            token=self._token,
            policy=self._policy,
            rate=RateLimit(per_minute=self._rpm),
            transport=self.transport,
            upstream_override=self._upstream_override,
        )
        runner = await serve_proxy(sock, app)
        log.info("gerrit proxy: listening on %s for 127.0.0.1:%d", sock, self.port)
        try:
            yield
        finally:
            await runner.cleanup()
            sock.unlink(missing_ok=True)
