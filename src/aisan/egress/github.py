# Copyright 2026 The aisan developers
# SPDX-License-Identifier: MIT

"""Connect plain git in an isolated box to GitHub through a host proxy.

Git configuration in the box rewrites GitHub SSH and HTTPS URLs to plain HTTP
and sends them to the in-box relay, so existing remotes work unchanged.
``aisan.proxy.github`` enforces the repository allowlist and attaches the host
token. Linux isolated boxes only, since the proxy does not authenticate clients.
"""

from __future__ import annotations

import logging
import os
import re
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path

from ..proxy.github import DEFAULT_RPM, HOST, GitHubPolicy, make_app
from ..proxy.http import RateLimit
from ..proxy.http import serve as serve_proxy
from ..upstream import DIRECT, Transport
from .base import Backend, PreflightError
from .reverse import read_token_file

log = logging.getLogger(__name__)

PORT = 8718

URL_PREFIXES = (
    f"https://{HOST}/",
    f"ssh://git@{HOST}/",
    f"git@{HOST}:",
)
_REMOTE_RE = re.compile(
    rf"(?:https://(?:[^/@]*@)?{re.escape(HOST)}/|ssh://git@{re.escape(HOST)}/"
    rf"|git@{re.escape(HOST)}:)(?P<repo>[^/]+/[^/]+?)/?",
    re.IGNORECASE,
)


def default_credentials() -> Path:
    """Return the host file holding the GitHub token."""
    config = os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config"
    return Path(config) / "aisan" / "github-token"


def repo_from_url(url: str) -> str | None:
    """Return ``owner/name`` from a GitHub remote URL, or ``None``."""
    m = _REMOTE_RE.fullmatch(url)
    return m["repo"] if m else None


class GitHubBackend(Backend):
    """Git fetch, and optionally push, for allowlisted GitHub repositories."""

    name = "github"
    port = PORT
    allows_git_fetch = True

    def __init__(
        self,
        repos: tuple[str, ...],
        *,
        push: bool = False,
        token_file: Path | None = None,
        rpm: int = DEFAULT_RPM,
        transport: Transport = DIRECT,
        upstream_override: Callable[[str], str] | None = None,
    ) -> None:
        if rpm <= 0:
            raise ValueError(f"GitHub rpm must be positive, got {rpm}")
        self._policy = GitHubPolicy(repos, push=push)
        self._token_file = token_file or default_credentials()
        self.credentials = (self._token_file,)
        self._rpm = rpm
        self.transport = transport
        self._upstream_override = upstream_override

    def git_config(self) -> tuple[tuple[str, str], ...]:
        base = f"http://{HOST}/"
        return (
            *((f"url.{base}.insteadOf", prefix) for prefix in URL_PREFIXES),
            (f"http.{base}.proxy", f"http://127.0.0.1:{self.port}"),
        )

    def policy_summary(self) -> str:
        return f"{self._policy.describe()} rpm={self._rpm}"

    async def _token(self) -> str:
        """Read the token per request, so replacing the file takes effect."""
        try:
            return read_token_file(self._token_file)
        except FileNotFoundError:
            if self._policy.push:
                raise
            return ""

    async def preflight(self) -> None:
        try:
            await self._token()
        except (OSError, ValueError) as e:
            raise PreflightError(
                self.name,
                f"cannot read the GitHub token: {e}",
                f"create {self._token_file} (mode 0600) with a fine-grained token"
                " that has Contents access to the repository",
            ) from e

    @asynccontextmanager
    async def serve(
        self, runtime_dir: Path, *, platform: str | None = None
    ) -> AsyncIterator[None]:
        del platform
        sock = self.socket_path(runtime_dir)
        app = make_app(
            token=self._token,
            policy=self._policy,
            rate=RateLimit(per_minute=self._rpm),
            transport=self.transport,
            upstream_override=self._upstream_override,
        )
        runner = await serve_proxy(sock, app)
        log.info("github proxy: listening on %s for 127.0.0.1:%d", sock, self.port)
        try:
            yield
        finally:
            await runner.cleanup()
            sock.unlink(missing_ok=True)
