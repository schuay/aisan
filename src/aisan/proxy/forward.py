# Copyright 2026 The aisan developers
# SPDX-License-Identifier: MIT

"""Host-side plain-HTTP forward proxy shared by policy-specific proxies.

Clients in a network-isolated box send absolute-form ``http://`` requests
through a loopback relay. The proxy checks each request against a
``ForwardPolicy``, replaces the client's credentials, and forwards over HTTPS.
``CONNECT`` and origin-form requests are refused, so TLS never starts in the box
and the proxy cannot serve as a general tunnel.
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable, Mapping
from typing import Protocol
from urllib.parse import urlsplit

from aiohttp import ClientSession, ClientTimeout, web
from yarl import URL

from ..upstream import DIRECT, Transport
from .http import (
    MAX_BODY_BYTES,
    LogGate,
    RateLimit,
    Responder,
    forward,
    read_capped_body,
)
from .policy import decision as policy_decision
from .policy import refusal as policy_refusal

_SESSION: web.AppKey[ClientSession] = web.AppKey("session")

_TIMEOUT = ClientTimeout(total=None, sock_read=300, sock_connect=30)


class ForwardPolicy(Protocol):
    """Decide which requests a forward proxy accepts."""

    def classify(self, method: str, host: str, raw_path: str, query: str) -> str | None:
        """Return the matched operation class, or ``None`` to refuse."""

    def check_body(self, kind: str, body: bytes) -> str | None:
        """Return refusal text for ``body``, or ``None`` to accept it."""


def validate_host(host: str) -> str:
    """Return ``host`` normalized for an exact-match allowlist."""
    h = host.strip().lower()
    if not h or "*" in h or "/" in h or ":" in h or any(c.isspace() for c in h):
        raise ValueError(f"invalid allowlist host: {host!r}")
    return h


def refuse(status: int, message: str) -> web.Response:
    return web.Response(
        status=status,
        text=message + "\n",
        content_type="text/plain",
    )


def _parse_target(request: web.Request, title: str) -> tuple[str, str, str] | str:
    """Validate an absolute-form plain-HTTP forward-proxy request target.

    Returns ``(host, raw_path, query)`` on success, or an error string (for 400).
    """
    if request.method == "CONNECT":
        return f"sandbox {title} proxy refuses CONNECT tunnels"
    raw = request.raw_path
    if not raw.startswith("http://"):
        return f"sandbox {title} proxy requires absolute-form http:// URLs"

    if "#" in raw:
        return "forward-proxy target URL must not include a fragment"
    try:
        u = urlsplit(raw)
        port = u.port
    except ValueError:
        return "invalid forward-proxy target URL"
    if u.scheme != "http" or not u.hostname:
        return "invalid forward-proxy target URL"
    if u.username is not None or u.password is not None:
        return "forward-proxy target URL must not include userinfo"
    if port not in (None, 80):
        return f"forward-proxy target URL must use default HTTP port, got {port}"

    host = u.hostname.lower()
    host_headers = request.headers.getall("Host", [])
    if len(host_headers) > 1:
        return "multiple Host headers are refused"
    if host_headers:
        hdr_host = host_headers[0].strip().lower().removesuffix(":80")
        if hdr_host != host:
            return (
                f"Host header {host_headers[0]!r} does not match target host {host!r}"
            )

    return host, u.path or "/", u.query


def make_forward_app(
    *,
    title: str,
    policy: ForwardPolicy,
    credential: Callable[[], Awaitable[str]],
    build_headers: Callable[[web.Request, str, str], Mapping[str, str]],
    rate: RateLimit,
    logger: logging.Logger,
    transport: Transport = DIRECT,
    upstream_override: Callable[[str], str] | None = None,
    canonical_body: Callable[[str, bytes], bytes] = lambda _kind, body: body,
    audit_detail: Callable[[str, str, bytes], str] = lambda _kind, _path, _body: "",
    respond: Responder | None = None,
) -> web.Application:
    """Build a forward proxy that applies ``policy`` to every request.

    ``title`` names the service in refusals and logs. ``build_headers`` takes
    the request, its operation class, and the host credential, and returns the
    complete upstream headers; nothing else from the client is forwarded.
    ``audit_detail`` adds text to the log line written for each non-GET request.

    ``upstream_override`` maps a validated target host to an upstream base URL
    (e.g. ``http://127.0.0.1:PORT``) for tests; production uses
    ``https://<host>``.
    """
    label = title.lower()
    gate = LogGate()

    async def handle(request: web.Request) -> web.StreamResponse:
        parsed = _parse_target(request, title)
        if isinstance(parsed, str):
            gate.warning(
                logger,
                "%s proxy: refused malformed request (%s %r): %s",
                label,
                request.method,
                request.raw_path,
                parsed,
            )
            return refuse(400, parsed)

        host, raw_path, query = parsed
        subject = f"{request.method} {host}{raw_path}"
        kind = policy_decision(
            lambda: policy.classify(request.method, host, raw_path, query),
            subject=subject,
        )
        if kind is None:
            gate.warning(logger, "%s proxy: denied %s", label, subject)
            return refuse(
                403,
                f"{title} proxy policy refused {request.method} http://{host}{raw_path}",
            )

        if not rate.allow():
            gate.warning(logger, "%s proxy: rate limit exceeded for %s", label, subject)
            return refuse(429, f"{title} proxy rate limit exceeded; retry shortly")

        try:
            body = await read_capped_body(request)
        except ValueError as e:
            gate.warning(
                logger, "%s proxy: unreadable body on %s: %s", label, subject, e
            )
            return refuse(400, "request body could not be decoded")
        if body is None:
            gate.warning(
                logger, "%s proxy: request body too large on %s", label, subject
            )
            return refuse(413, f"request body exceeds {MAX_BODY_BYTES} bytes")

        body_error = policy_refusal(
            lambda: policy.check_body(kind, body), subject=subject
        )
        if body_error is not None:
            gate.warning(
                logger, "%s proxy: body refused on %s: %s", label, subject, body_error
            )
            return refuse(403, body_error)

        try:
            secret = await credential()
        except Exception as e:
            # The details (host paths, account names) stay in the host log.
            gate.warning(logger, "%s proxy: failed to mint credential: %s", label, e)
            return refuse(503, f"{title} proxy cannot mint host credential")

        if request.method != "GET":
            detail = audit_detail(kind, raw_path, body)
            logger.info(
                "%s audit: %s host=%s path=%s%s",
                label,
                request.method,
                host,
                raw_path,
                f" {detail}" if detail else "",
            )

        base = upstream_override(host) if upstream_override else f"https://{host}"
        target = f"{base}{raw_path}" + (f"?{query}" if query else "")
        return await forward(
            request,
            request.app[_SESSION],
            # encoded=True forwards the exact path the policy matched.
            url=URL(target, encoded=True),  # type: ignore[arg-type]
            body=canonical_body(kind, body),
            headers=build_headers(request, kind, secret),
            refuse=refuse,
            logger=logger,
            gate=gate,
            label=label,
            origin=host,
            respond=respond,
        )

    # Dispatch through a middleware rather than a `/{tail:.*}` route so
    # authority-form requests like `CONNECT host:443` (which have no leading
    # `/`) still reach `handle` and get an explicit logged 400 instead of
    # aiohttp's bare 404.
    @web.middleware
    async def _dispatch(request: web.Request, handler) -> web.StreamResponse:
        del handler
        return await handle(request)

    app = web.Application(
        client_max_size=MAX_BODY_BYTES + 1,
        middlewares=[_dispatch],
    )

    async def _startup(a: web.Application) -> None:
        a[_SESSION] = transport.session(timeout=_TIMEOUT)

    async def _cleanup(a: web.Application) -> None:
        await a[_SESSION].close()

    app.on_startup.append(_startup)
    app.on_cleanup.append(_cleanup)
    return app
