# Copyright 2026 The aisan developers
# SPDX-License-Identifier: MIT

"""Host-side generic HTTP reverse proxy with declarative route allowlists.

Each instance serves one fixed upstream origin, checks every request's method
and raw path against an explicit allowlist, strips client credentials and
non-allowlisted headers, attaches the host credential, and forwards over the
configured ``Transport`` without following redirects.

Used by ``aisan.egress.reverse`` to expose small HTTP/REST tools inside
network-isolated boxes (and authenticated host-loopback boxes on ``--net`` or
macOS Seatbelt) without writing a bespoke proxy per tool.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from dataclasses import dataclass

from aiohttp import ClientSession, ClientTimeout, web
from yarl import URL

from ..upstream import DIRECT, Transport, upstream_origin, validate_upstream
from .http import (
    MAX_BODY_BYTES,
    LogGate,
    RateLimit,
    bearer_token,
    forward,
    read_capped_body,
    request_path,
    serve,
    token_matches,
)
from .policy import permits as policy_permits

__all__ = [
    "ALLOWED_METHODS",
    "DEFAULT_ALLOW_HEADERS",
    "DEFAULT_RPM",
    "ReversePolicy",
    "RouteRule",
    "make_app",
    "serve",
]

log = logging.getLogger(__name__)

_SESSION: web.AppKey[ClientSession] = web.AppKey("session")

ALLOWED_METHODS = frozenset({"GET", "HEAD", "POST", "PUT", "PATCH", "DELETE"})
DEFAULT_ALLOW_HEADERS: tuple[str, ...] = ("Content-Type", "Accept")
DEFAULT_RPM = 120

_TIMEOUT = ClientTimeout(total=None, sock_read=120, sock_connect=30)

# Reject encoded traversal, double-encoding, backslashes, duplicate slashes,
# null bytes, spaces, and control characters before route matching.
_FORBIDDEN_RAW_PATH_RE = re.compile(r"(?:%25|%2[Ee]|%5[Cc]|%00|\\|//|[\x00-\x20\x7f])")
_FORBIDDEN_QUERY_RE = re.compile(r"(?:#|[\x00-\x1f\x7f])")
_HEADER_NAME_RE = re.compile(r"^[A-Za-z0-9!#$%&'*+.^_`|~-]+$")

# Headers that control framing, routing, auth, or hop-by-hop behavior must
# never be copied from the box. Content-Encoding is included because aiohttp
# transparently inflates compressed request bodies.
_FORBIDDEN_REQUEST_HEADERS = frozenset(
    {
        "authorization",
        "connection",
        "content-encoding",
        "content-length",
        "cookie",
        "forwarded",
        "host",
        "keep-alive",
        "te",
        "trailer",
        "transfer-encoding",
        "upgrade",
        "x-forwarded-for",
        "x-forwarded-host",
        "x-forwarded-proto",
    }
)

# One non-empty path segment other than "." or "..".
_SEG_RE = r"(?![.]{1,2}(?:/|$))[^/]+"


def validate_header_name(name: object, field: str = "header") -> str:
    """Validate an HTTP header field name."""
    if not isinstance(name, str) or not _HEADER_NAME_RE.fullmatch(name):
        raise ValueError(f"{field}: invalid HTTP header name {name!r}")
    return name


def validate_allow_headers(headers: tuple[str, ...]) -> tuple[str, ...]:
    """Validate and deduplicate client request headers allowed to pass through."""
    out: list[str] = []
    seen: set[str] = set()
    for raw in headers:
        name = validate_header_name(raw, "allow_headers")
        low = name.lower()
        if low in _FORBIDDEN_REQUEST_HEADERS or low.startswith("proxy-"):
            raise ValueError(
                f"allow_headers: header {name!r} may not be forwarded from the box"
            )
        if low not in seen:
            seen.add(low)
            out.append(name)
    return tuple(out)


def _compile_path_pattern(pattern: str) -> re.Pattern[str]:
    """Compile a raw-path allowlist pattern into a fullmatch regex.

    ``*`` matches one non-dot path segment; trailing ``/**`` matches one or more
    non-dot path segments. Partial-segment globs and percent-escapes are refused.
    """
    if (
        not pattern.startswith("/")
        or any(c.isspace() or ord(c) < 32 or ord(c) == 127 for c in pattern)
        or any(c in pattern for c in ("?", "#", "\\", "%"))
        or "//" in pattern
    ):
        raise ValueError(f"invalid route path pattern {pattern!r}")
    if pattern == "/":
        return re.compile(r"^/$")

    parts = pattern[1:].split("/")
    compiled: list[str] = []
    for idx, seg in enumerate(parts):
        if seg in (".", ".."):
            raise ValueError(
                f"route path pattern {pattern!r} must not contain dot segments"
            )
        if seg == "**":
            if idx != len(parts) - 1:
                raise ValueError(
                    f"route path pattern {pattern!r}: '**' is only allowed as the final segment"
                )
            compiled.append(rf"{_SEG_RE}(?:/{_SEG_RE})*")
        elif seg == "*":
            compiled.append(_SEG_RE)
        elif "*" in seg:
            raise ValueError(
                f"route path pattern {pattern!r}: '*' must occupy a whole path segment"
            )
        else:
            compiled.append(re.escape(seg))
    return re.compile(r"^/" + "/".join(compiled) + r"$")


@dataclass(frozen=True)
class RouteRule:
    """One permitted ``(method, raw_path)`` rule."""

    method: str
    pattern: str
    _regex: re.Pattern[str]

    @classmethod
    def parse(cls, spec: str) -> RouteRule:
        if not isinstance(spec, str) or not spec.strip():
            raise ValueError(f"invalid route rule {spec!r}")
        if spec != spec.strip() or any(ord(c) < 32 or ord(c) == 127 for c in spec):
            raise ValueError(
                f"route rule {spec!r} must not have leading/trailing whitespace or control characters"
            )
        tokens = spec.split(" ")
        if len(tokens) != 2:
            raise ValueError(
                f"route rule {spec!r} must have the form 'METHOD /path/pattern'"
            )
        method, pattern = tokens
        if method not in ALLOWED_METHODS:
            allowed = ", ".join(sorted(ALLOWED_METHODS))
            raise ValueError(
                f"route rule {spec!r}: unsupported method {method!r} (expected one of {allowed})"
            )
        return cls(
            method=method, pattern=pattern, _regex=_compile_path_pattern(pattern)
        )

    def matches(self, method: str, raw_path: str) -> bool:
        return method == self.method and self._regex.fullmatch(raw_path) is not None

    def __str__(self) -> str:
        return f"{self.method} {self.pattern}"


@dataclass(frozen=True)
class ReversePolicy:
    """Allowlist policy for one generic reverse-proxy route."""

    rules: tuple[RouteRule, ...]
    allow_headers: tuple[str, ...] = DEFAULT_ALLOW_HEADERS
    max_body_bytes: int = MAX_BODY_BYTES

    def __post_init__(self) -> None:
        if not self.rules:
            raise ValueError("ReversePolicy requires at least one allow rule")
        if isinstance(self.max_body_bytes, bool) or not isinstance(
            self.max_body_bytes, int
        ):
            raise TypeError("max_body_bytes must be an integer")
        if not 1 <= self.max_body_bytes <= MAX_BODY_BYTES:
            raise ValueError(
                f"max_body_bytes must be between 1 and {MAX_BODY_BYTES}, got {self.max_body_bytes}"
            )
        object.__setattr__(
            self, "allow_headers", validate_allow_headers(self.allow_headers)
        )

    @classmethod
    def from_strings(
        cls,
        allow: tuple[str, ...] | list[str],
        *,
        allow_headers: tuple[str, ...] = DEFAULT_ALLOW_HEADERS,
        max_body_bytes: int = MAX_BODY_BYTES,
    ) -> ReversePolicy:
        rules = tuple(RouteRule.parse(item) for item in allow)
        return cls(
            rules=rules, allow_headers=allow_headers, max_body_bytes=max_body_bytes
        )

    def permits(self, method: str, raw_path: str) -> bool:
        if not raw_path.startswith("/") or _FORBIDDEN_RAW_PATH_RE.search(raw_path):
            return False
        return any(rule.matches(method, raw_path) for rule in self.rules)

    def describe(self) -> str:
        listed = ", ".join(str(r) for r in self.rules)
        return f"allow=[{listed}]"


def _presented_client_token(
    request: web.Request, auth_header: str, auth_scheme: str
) -> str | None:
    """Extract the client's presented proxy token for shared-network mode."""
    if auth_header.lower() == "authorization" and auth_scheme.lower() == "bearer":
        return bearer_token(request)
    values = request.headers.getall(auth_header, [])
    if len(values) != 1:
        return None
    raw = values[0]
    if not auth_scheme:
        return raw or None
    scheme, sep, value = raw.partition(" ")
    if not sep or scheme.lower() != auth_scheme.lower() or not value or " " in value:
        return None
    return value


def _refuse(status: int, message: str) -> web.Response:
    return web.json_response({"error": message}, status=status)


def make_app(
    *,
    upstream: str,
    policy: ReversePolicy,
    token: Callable[[], str] | None = None,
    auth_header: str = "Authorization",
    auth_scheme: str = "Bearer",
    client_token: str | None = None,
    rate: RateLimit | None = None,
    transport: Transport = DIRECT,
    label: str = "reverse",
) -> web.Application:
    """Build an aiohttp reverse-proxy application for one upstream origin."""
    base = validate_upstream(upstream, f"{label}.upstream")
    origin = upstream_origin(base)
    header_name = validate_header_name(auth_header, f"{label}.auth_header")
    if not isinstance(auth_scheme, str) or any(
        c.isspace() or ord(c) < 32 or ord(c) == 127 for c in auth_scheme
    ):
        raise ValueError(f"{label}.auth_scheme: invalid auth scheme {auth_scheme!r}")
    if header_name.lower() in {h.lower() for h in policy.allow_headers}:
        raise ValueError(
            f"{label}: auth_header {header_name!r} may not also appear in allow_headers"
        )
    limiter = rate or RateLimit(per_minute=DEFAULT_RPM)
    gate = LogGate()

    async def handle(request: web.Request) -> web.StreamResponse:
        # Check proxy auth first on shared loopback so unauthenticated callers
        # cannot probe the route allowlist.
        if client_token is not None:
            presented = _presented_client_token(request, header_name, auth_scheme)
            if not token_matches(presented, client_token):
                gate.warning(
                    log,
                    "%s proxy: rejected request with invalid proxy token (%s %s)",
                    label,
                    request.method,
                    request_path(request),
                )
                return _refuse(401, "missing or invalid sandbox proxy token")

        if request.method == "CONNECT" or not request.raw_path.startswith("/"):
            gate.warning(
                log,
                "%s proxy: refused non-origin-form request (%s %r)",
                label,
                request.method,
                request.raw_path,
            )
            return _refuse(400, "sandbox proxy requires origin-form HTTP requests")

        raw_path = request_path(request)
        raw_query = request.rel_url.raw_query_string
        if raw_query and _FORBIDDEN_QUERY_RE.search(raw_query):
            gate.warning(
                log,
                "%s proxy: refused malformed query on %s %s",
                label,
                request.method,
                raw_path,
            )
            return _refuse(400, "malformed request query")

        subject = f"{request.method} {raw_path}"
        if not policy_permits(
            lambda: policy.permits(request.method, raw_path), subject=subject
        ):
            gate.warning(log, "%s proxy: denied %s", label, subject)
            return _refuse(403, f"sandbox proxy refused {subject}")

        if not limiter.allow():
            gate.warning(log, "%s proxy: rate limit exceeded for %s", label, subject)
            return _refuse(429, "sandbox proxy rate limit exceeded; retry shortly")

        try:
            body = await read_capped_body(request)
        except ValueError as e:
            gate.warning(log, "%s proxy: unreadable body on %s: %s", label, subject, e)
            return _refuse(400, "request body could not be decoded")
        if body is None or len(body) > policy.max_body_bytes:
            gate.warning(log, "%s proxy: request body too large on %s", label, subject)
            return _refuse(413, f"request body exceeds {policy.max_body_bytes} bytes")

        headers: dict[str, str] = {}
        for name in policy.allow_headers:
            if (value := request.headers.get(name)) is not None:
                headers[name] = value

        if token is not None:
            try:
                secret = token()
            except Exception as e:
                gate.warning(
                    log, "%s proxy: failed to load host credential: %s", label, e
                )
                return _refuse(503, "sandbox proxy cannot load host credential")
            if not secret or any(ord(c) < 32 or ord(c) == 127 for c in secret):
                gate.warning(log, "%s proxy: invalid host credential value", label)
                return _refuse(503, "sandbox proxy cannot load host credential")
            headers[header_name] = f"{auth_scheme} {secret}" if auth_scheme else secret

        target_str = f"{base}{raw_path}" + (f"?{raw_query}" if raw_query else "")
        upstream_url = URL(target_str, encoded=True)
        return await forward(
            request,
            request.app[_SESSION],
            url=upstream_url,  # type: ignore[arg-type]
            body=body,
            headers=headers,
            refuse=_refuse,
            logger=log,
            gate=gate,
            label=label,
            origin=origin,
            failure_detail=False,
        )

    # Dispatch via middleware so authority-form requests such as CONNECT receive
    # an explicit logged 400 rather than aiohttp's bare 404.
    @web.middleware
    async def _dispatch(request: web.Request, handler) -> web.StreamResponse:
        del handler
        return await handle(request)

    app = web.Application(
        client_max_size=policy.max_body_bytes + 1,
        middlewares=[_dispatch],
    )

    async def _startup(a: web.Application) -> None:
        a[_SESSION] = transport.session(timeout=_TIMEOUT)

    async def _cleanup(a: web.Application) -> None:
        await a[_SESSION].close()

    app.on_startup.append(_startup)
    app.on_cleanup.append(_cleanup)
    return app
