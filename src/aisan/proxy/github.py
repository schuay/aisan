# Copyright 2026 The aisan developers
# SPDX-License-Identifier: MIT

"""Host-side forward proxy for git access to allowlisted GitHub repositories.

Only git smart HTTP is accepted: no REST or GraphQL API, and no LFS. Pushes are
refused unless the policy enables them. An enabled push may update or delete any
ref that the host token can change.
"""

from __future__ import annotations

import logging
import re
from base64 import b64encode
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from aiohttp import ClientResponse, web

from ..upstream import DIRECT, Transport
from .forward import make_forward_app, refuse
from .git import classify_git, git_request_headers
from .http import RateLimit

__all__ = ["DEFAULT_RPM", "HOST", "GitHubPolicy", "make_app"]

log = logging.getLogger(__name__)

HOST = "github.com"
DEFAULT_RPM = 300

_REPO_RE = re.compile(r"[A-Za-z0-9_][A-Za-z0-9._-]*/[A-Za-z0-9_][A-Za-z0-9._-]*")


def _normalize_repo(repo: str) -> str:
    """GitHub ignores case and an optional ``.git`` suffix."""
    return repo.lower().removesuffix(".git")


@dataclass(frozen=True)
class GitHubPolicy:
    """Allow git access to exact ``owner/name`` repositories."""

    repos: tuple[str, ...]
    push: bool = False

    def __post_init__(self) -> None:
        if not self.repos:
            raise ValueError("GitHubPolicy requires at least one repository")
        for repo in self.repos:
            if _REPO_RE.fullmatch(repo) is None:
                raise ValueError(f"invalid GitHub repository: {repo!r}")
        object.__setattr__(
            self, "repos", tuple(dict.fromkeys(map(_normalize_repo, self.repos)))
        )

    def classify(self, method: str, host: str, raw_path: str, query: str) -> str | None:
        """Return the git service name, or ``None`` if refused."""
        if host != HOST:
            return None
        git = classify_git(method, raw_path, query, push=self.push)
        if git is None or _normalize_repo(git.project) not in self.repos:
            return None
        return git.service

    def check_body(self, kind: str, body: bytes) -> str | None:
        del kind, body
        return None

    def describe(self) -> str:
        """One-line summary for ``aisan explain``."""
        return f"repos=[{', '.join(self.repos)}] push={str(self.push).lower()}"


def _build_headers(request: web.Request, kind: str, token: str) -> dict[str, str]:
    del kind
    headers = git_request_headers(request)
    if token:
        basic = b64encode(f"x-access-token:{token}".encode()).decode()
        headers["Authorization"] = f"Basic {basic}"
    return headers


async def _explain_unauthorized(up: ClientResponse) -> web.StreamResponse | None:
    """Replace a 401, which would make git prompt for credentials in the box."""
    if up.status != 401:
        return None
    log.warning("github proxy: upstream rejected the host credential")
    return refuse(
        403, "GitHub refused access: the host token is missing, invalid, or expired"
    )


def make_app(
    *,
    token: Callable[[], Awaitable[str]],
    policy: GitHubPolicy,
    rate: RateLimit | None = None,
    transport: Transport = DIRECT,
    upstream_override: Callable[[str], str] | None = None,
) -> web.Application:
    """Build the GitHub proxy. An empty ``token`` result fetches anonymously."""
    return make_forward_app(
        title="GitHub",
        policy=policy,
        credential=token,
        build_headers=_build_headers,
        rate=rate or RateLimit(per_minute=DEFAULT_RPM),
        logger=log,
        transport=transport,
        upstream_override=upstream_override,
        respond=_explain_unauthorized,
    )
