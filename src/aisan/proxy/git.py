# Copyright 2026 The aisan developers
# SPDX-License-Identifier: MIT

"""Match git smart HTTP requests for the host-side forward proxies."""

from __future__ import annotations

import re
from dataclasses import dataclass

from aiohttp import web

__all__ = [
    "FORBIDDEN_RAW_PATH_RE",
    "RECEIVE_PACK",
    "UPLOAD_PACK",
    "GitRequest",
    "classify_git",
    "git_request_headers",
]

UPLOAD_PACK = "git-upload-pack"
RECEIVE_PACK = "git-receive-pack"

# Suspicious sequences to reject before matching any raw path.
FORBIDDEN_RAW_PATH_RE = re.compile(r"(?:%25|%2[Ee]|%5[Cc]|%00|\\|//|[\x00-\x20\x7f])")

# Segments cannot start with ".", which excludes "." and "..".
_SEGMENT = r"[A-Za-z0-9_][A-Za-z0-9._-]*"
_REQUEST_RE = re.compile(
    rf"/(?P<project>{_SEGMENT}(?:/{_SEGMENT})*)"
    rf"/(?P<endpoint>info/refs|{UPLOAD_PACK}|{RECEIVE_PACK})"
)

# Never Content-Encoding: aiohttp transparently inflates a gzipped request
# body, so forwarding the header would mislabel the plaintext upstream (git
# gzips upload-pack negotiation above ~1 KiB of "have" lines).
_REQUEST_HEADERS = ("Content-Type", "Accept", "Git-Protocol")


@dataclass(frozen=True)
class GitRequest:
    project: str
    service: str


def classify_git(
    method: str, raw_path: str, query: str, *, push: bool = False
) -> GitRequest | None:
    """Parse a fetch request, or a push request if ``push`` is set.

    Return ``None`` for anything else.
    """
    if FORBIDDEN_RAW_PATH_RE.search(raw_path):
        return None
    m = _REQUEST_RE.fullmatch(raw_path)
    if m is None:
        return None
    endpoint = m["endpoint"]
    if method == "GET" and endpoint == "info/refs":
        prefix, _, service = query.partition("=")
        if prefix != "service":
            return None
    elif method == "POST" and endpoint != "info/refs" and not query:
        service = endpoint
    else:
        return None
    if service == UPLOAD_PACK or (push and service == RECEIVE_PACK):
        return GitRequest(m["project"], service)
    return None


def git_request_headers(request: web.Request) -> dict[str, str]:
    """Return the client headers that git smart HTTP needs upstream."""
    return {
        name: value
        for name in _REQUEST_HEADERS
        if (value := request.headers.get(name)) is not None
    }
