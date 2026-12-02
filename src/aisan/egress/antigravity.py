# Copyright 2026 The aisan developers
# SPDX-License-Identifier: MIT

"""Connect a boxed Antigravity CLI to Cloud Code through a host proxy.

The boxed client reads its login from a token file when no D-Bus session bus
is reachable, which is always the case in a box. That file holds a
placeholder, or the per-activation proxy token when the box shares the host
network; the client presents its ``access_token`` as a bearer and has no
refresh token to redeem. ``CLOUD_CODE_URL`` and ``USER_INFO_OVERRIDE_URL``
point the client at the loopback proxy.

``aisan.proxy.antigravity`` filters and forwards the requests. The host
credential is injected, so another build of the client can supply its own.
"""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Protocol

from ..proxy.antigravity import Profile, make_app
from ..proxy.gemini import BodyPolicy
from ..proxy.http import RateLimit, serve_tcp
from ..proxy.http import serve as serve_proxy
from ..sandbox import BindOver, BindSpec, PinnedSymlink, host_platform
from ..statedir import write_sealed
from ..upstream import DIRECT, Transport
from .base import (
    PLACEHOLDER_KEY,
    SHARED_PORT_MARKER,
    Backend,
    BackendActivation,
    PreflightError,
)

log = logging.getLogger(__name__)

__all__ = [
    "CLOUD_CODE_URL_ENV",
    "PORT",
    "USER_INFO_URL_ENV",
    "AntigravityBackend",
    "Credential",
    "box_token_file",
]

PORT = 8716
CLOUD_CODE_URL_ENV = "CLOUD_CODE_URL"
USER_INFO_URL_ENV = "USER_INFO_OVERRIDE_URL"
_BOX_TOKEN_NAME = "antigravity-oauth-token"  # noqa: S105 -- a file name


class Credential(Protocol):
    """A host login the proxy presents upstream."""

    #: Host paths holding the login or its fallback store, for mount guards.
    files: tuple[Path, ...]

    async def token(self) -> str:
        """Return a currently valid access token."""
        ...

    async def check(self, backend: str) -> None:
        """Raise ``PreflightError`` if no valid token is available."""
        ...


def box_token_file(access_token: str) -> str:
    """Return the client's token file for a box.

    Antigravity CLI 1.5.17 accepts this shape as a consumer login. The file
    holds no refresh token: the client calls some Google hosts directly, and
    with host networking those reject the box's bearer with a 401. A client
    holding a refresh token then redeems it, and the failed redemption of a
    placeholder fails every later request, including those to the proxy.
    Without one, the client keeps presenting the access token.
    """
    return json.dumps(
        {
            "token": {
                "access_token": access_token,
                "token_type": "Bearer",
                "expiry": "2099-01-01T00:00:00.000000000+00:00",
                "expires_in": 3599,
            },
            "auth_method": "consumer",
        }
    )


class AntigravityBackend(Backend):
    """Cloud Code through a host proxy on loopback ``PORT``."""

    name = "antigravity"
    port = PORT
    supports_shared_net = True

    def __init__(
        self,
        *,
        credential: Credential,
        profile: Profile | None = None,
        token_file: Path,
        rpm: int = 120,
        port: int = PORT,
        transport: Transport = DIRECT,
        models: tuple[str, ...] = (),
    ) -> None:
        """``token_file`` is the path at which the boxed client reads its login.

        ``models`` restricts model calls to the named model ids; empty leaves
        the choice to the box, which is what an interactive session wants.
        """
        self._credential = credential
        self._profile = profile or Profile()
        self._token_file = token_file
        self.credentials = credential.files
        self.transport = transport
        self._rpm = rpm
        self._models = frozenset(models) or None
        self.port = port

    def client_env(self) -> dict[str, str]:
        return self._client_env(self.port)

    def _client_env(self, port: int | str) -> dict[str, str]:
        base = f"http://127.0.0.1:{port}"
        return {CLOUD_CODE_URL_ENV: base, USER_INFO_URL_ENV: f"{base}/userinfo"}

    def shared_client_env_description(self) -> dict[str, str]:
        return self._client_env(SHARED_PORT_MARKER)

    def box_binds(
        self, runtime_dir: Path, *, platform: str | None = None
    ) -> list[BindSpec]:
        src = self.client_file(runtime_dir, _BOX_TOKEN_NAME)
        target_platform = host_platform() if platform is None else platform
        if target_platform == "darwin":
            return [PinnedSymlink(src, self._token_file)]
        return [BindOver(src, self._token_file)]

    def prepare(self, runtime_dir: Path) -> None:
        # Keep the file a concurrent session's client is reading.
        if self.lease and self.client_file(runtime_dir, _BOX_TOKEN_NAME).exists():
            return
        self._write_box_token(runtime_dir, PLACEHOLDER_KEY)

    def _write_box_token(self, runtime_dir: Path, access_token: str) -> None:
        write_sealed(
            self.client_file(runtime_dir, _BOX_TOKEN_NAME),
            box_token_file(access_token),
        )

    async def preflight(self) -> None:
        """Check the upstream and the credential before starting the box.

        Check connectivity first because refreshing a login needs the network.
        """
        await self._check_upstream()
        await self._credential.check(self.name)

    async def _check_upstream(self) -> None:
        # Any HTTP response proves connectivity. Don't follow redirects.
        from aiohttp import ClientError, ClientTimeout

        upstream = self._profile.upstream
        fix = "check the network"
        try:
            async with (
                self.transport.session(ClientTimeout(total=10)) as session,
                session.get(upstream, allow_redirects=False),
            ):
                pass
        except ClientError as e:
            raise PreflightError(
                self.name, f"upstream {upstream} does not answer: {e}", fix
            ) from e
        except TimeoutError as e:
            raise PreflightError(
                self.name, f"upstream {upstream} timed out", fix
            ) from e

    @asynccontextmanager
    async def serve(
        self, runtime_dir: Path, *, platform: str | None = None
    ) -> AsyncIterator[None]:
        sock = self.socket_path(runtime_dir)
        app = make_app(
            token=self._credential.token,
            client_token=PLACEHOLDER_KEY,
            profile=self._profile,
            models=self._models,
            rate=RateLimit(per_minute=self._rpm),
            transport=self.transport,
        )
        runner = await serve_proxy(sock, app)
        log.info("antigravity proxy: listening on %s for 127.0.0.1:%d", sock, self.port)
        try:
            yield
        finally:
            await runner.cleanup()
            sock.unlink(missing_ok=True)

    @asynccontextmanager
    async def serve_shared(
        self, runtime_dir: Path, *, isolated: bool = False
    ) -> AsyncIterator[BackendActivation]:
        client_token, new = self.proxy_token()
        if new or not self.client_file(runtime_dir, _BOX_TOKEN_NAME).exists():
            self._write_box_token(runtime_dir, client_token)
        body = BodyPolicy() if isolated else BodyPolicy.for_shared_network()
        app = make_app(
            token=self._credential.token,
            client_token=client_token,
            profile=self._profile,
            body=body,
            models=self._models,
            rate=RateLimit(per_minute=self._rpm),
            transport=self.transport,
        )
        runner, port = await serve_tcp(app)
        log.info("antigravity proxy: listening on 127.0.0.1:%d", port)
        try:
            yield BackendActivation(port, self._client_env(port))
        finally:
            await runner.cleanup()
