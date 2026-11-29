# Copyright 2026 The aisan developers
# SPDX-License-Identifier: MIT

"""Host-side plain-HTTP forward proxy for Gerrit REST and read-only git.

A network-isolated box points ``v8-utils`` (via ``V8_UTILS_GERRIT_BROKER``) at
an in-box loopback relay connected to this proxy's UNIX socket. Clients send
absolute-form plain ``http://`` requests (never ``CONNECT`` or origin-form):

- REST endpoints on allowlisted review hosts (default
  ``chromium-review.googlesource.com``): reads, private drafts (create/edit/
  delete), and label-only ``POST .../review`` (default ``Commit-Queue`` 0/1).
  Publishing comments or messages is disallowed by design.
- Git smart HTTP on allowlisted git hosts (default
  ``chromium.googlesource.com``): read-only ``git-upload-pack`` (fetch) only.
  ``git-receive-pack`` (push) is refused.

Every policy decision runs through ``aisan.proxy.policy`` so unexpected errors
fail closed. Client credentials and headers are dropped; the proxy attaches the
host-minted bearer token and forwards over HTTPS through ``Transport``.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from urllib.parse import urlsplit

from aiohttp import ClientSession, ClientTimeout, web
from yarl import URL

from ..upstream import DIRECT, Transport
from .http import (
    MAX_BODY_BYTES,
    LogGate,
    RateLimit,
    forward,
    load_json_unambiguous,
    quoted_names,
    read_capped_body,
    serve,
)
from .policy import decision as policy_decision
from .policy import refusal as policy_refusal

__all__ = [
    "DEFAULT_GIT_HOSTS",
    "DEFAULT_LABELS",
    "DEFAULT_REST_HOSTS",
    "DEFAULT_RPM",
    "GerritPolicy",
    "make_app",
    "serve",
]

log = logging.getLogger(__name__)

_SESSION: web.AppKey[ClientSession] = web.AppKey("session")

DEFAULT_REST_HOSTS: tuple[str, ...] = ("chromium-review.googlesource.com",)
DEFAULT_GIT_HOSTS: tuple[str, ...] = ("chromium.googlesource.com",)
DEFAULT_LABELS: Mapping[str, tuple[int, ...]] = {"Commit-Queue": (0, 1)}
DEFAULT_RPM = 300

_TIMEOUT = ClientTimeout(total=None, sock_read=300, sock_connect=30)

# Strict raw-path grammar. Matching runs on the un-decoded raw path so encoded
# traversal or extra slashes cannot smuggle past the allowlist.
#
# Project segments cannot start with ".", structurally excluding "." and "..".
_PROJ_SEG = r"[A-Za-z0-9_][A-Za-z0-9._-]*"
# Change ID: bare positive number, or percent-encoded project~number (e.g.
# "v8%2Fv8~7650974"). Raw "/" is forbidden inside the change ID segment.
_CHANGE_ID = rf"(?:(?:{_PROJ_SEG}(?:%2[Ff]{_PROJ_SEG})*)~)?[1-9][0-9]*"
# Revision: "current", positive patchset integer, or 40-char lowercase SHA-1.
_REVISION = r"(?:current|[1-9][0-9]*|[0-9a-f]{40})"
# Draft comment ID: Gerrit UUID (hex + underscore/dash), never "." or "..".
_DRAFT_ID = r"(?![.]{1,2}$)[A-Za-z0-9_.-]{1,128}"
# Git repository path: one or more project segments separated by "/".
_GIT_PROJECT = rf"{_PROJ_SEG}(?:/{_PROJ_SEG})*"

_REST_GET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^/a/accounts/self$"),
    re.compile(r"^/a/changes/$"),
    re.compile(rf"^/a/changes/{_CHANGE_ID}$"),
    re.compile(rf"^/a/changes/{_CHANGE_ID}/comments$"),
    re.compile(rf"^/a/changes/{_CHANGE_ID}/drafts$"),
    re.compile(rf"^/a/changes/{_CHANGE_ID}/revisions/{_REVISION}$"),
    re.compile(rf"^/a/changes/{_CHANGE_ID}/revisions/{_REVISION}/commit$"),
    re.compile(rf"^/a/changes/{_CHANGE_ID}/revisions/{_REVISION}/files$"),
)
_REST_PUT_DRAFT_RE = re.compile(
    rf"^/a/changes/(?P<cid>{_CHANGE_ID})/revisions/{_REVISION}/drafts(?:/{_DRAFT_ID})?$"
)
_REST_DELETE_DRAFT_RE = re.compile(
    rf"^/a/changes/(?P<cid>{_CHANGE_ID})/revisions/{_REVISION}/drafts/{_DRAFT_ID}$"
)
_REST_POST_REVIEW_RE = re.compile(
    rf"^/a/changes/(?P<cid>{_CHANGE_ID})/revisions/{_REVISION}/review$"
)

_GIT_INFO_REFS_RE = re.compile(rf"^/{_GIT_PROJECT}/info/refs$")
_GIT_UPLOAD_PACK_RE = re.compile(rf"^/{_GIT_PROJECT}/git-upload-pack$")

# Suspicious sequences rejected before pattern matching.
_FORBIDDEN_RAW_PATH_RE = re.compile(r"(?:%25|%2[Ee]|%5[Cc]|%00|\\|//|[\x00-\x20\x7f])")
_REVIEW_ALLOWED_KEYS = frozenset({"labels", "drafts"})
# Never Content-Encoding: aiohttp transparently inflates a gzipped request
# body, so forwarding the header would mislabel the plaintext upstream (git
# gzips upload-pack negotiation above ~1 KiB of "have" lines).
_GIT_ALLOWED_REQUEST_HEADERS: tuple[str, ...] = (
    "Content-Type",
    "Accept",
    "Git-Protocol",
)
_JSON_CONTENT_TYPE = "application/json; charset=utf-8"


@dataclass(frozen=True)
class GerritPolicy:
    """Allowlist policy for the host-side Gerrit forward proxy.

    Publishing comments or messages is disallowed by design: ``POST .../review``
    may only set allowlisted label votes (default ``Commit-Queue`` 0 or 1).
    ``git-receive-pack`` (push) is refused.
    """

    rest_hosts: tuple[str, ...] = DEFAULT_REST_HOSTS
    git_hosts: tuple[str, ...] = DEFAULT_GIT_HOSTS
    labels: Mapping[str, tuple[int, ...]] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        rest = tuple(_validate_host(h) for h in self.rest_hosts)
        git = tuple(_validate_host(h) for h in self.git_hosts)
        if not rest and not git:
            raise ValueError("GerritPolicy requires at least one allowed host")
        raw_labels = DEFAULT_LABELS if self.labels is None else self.labels
        cleaned_labels: dict[str, tuple[int, ...]] = {}
        for name, values in raw_labels.items():
            if not isinstance(name, str) or not name:
                raise ValueError(f"invalid Gerrit label name: {name!r}")
            vals: list[int] = []
            for v in values:
                if isinstance(v, bool) or not isinstance(v, int):
                    raise TypeError(
                        f"Gerrit label {name!r} values must be integers, got {v!r}"
                    )
                vals.append(v)
            cleaned_labels[name] = tuple(dict.fromkeys(vals))
        object.__setattr__(self, "rest_hosts", rest)
        object.__setattr__(self, "git_hosts", git)
        object.__setattr__(self, "labels", cleaned_labels)

    def classify(self, method: str, host: str, raw_path: str, query: str) -> str | None:
        """Return the matched operation class, or ``None`` if refused.

        Classes: ``"rest-read"``, ``"rest-draft-put"``, ``"rest-draft-delete"``,
        ``"rest-review"``, ``"git-upload"``.
        """
        if not raw_path.startswith("/") or _FORBIDDEN_RAW_PATH_RE.search(raw_path):
            return None

        # A self-hosted Gerrit may serve REST and git on one host, so a REST
        # miss falls through to the git rules.
        if host in self.rest_hosts and (
            kind := self._classify_rest(method, raw_path, query)
        ):
            return kind

        if host in self.git_hosts:
            if (
                method == "GET"
                and _GIT_INFO_REFS_RE.fullmatch(raw_path)
                and query == "service=git-upload-pack"
            ):
                return "git-upload"
            if (
                method == "POST"
                and _GIT_UPLOAD_PACK_RE.fullmatch(raw_path)
                and not query
            ):
                return "git-upload"
            return None

        return None

    @staticmethod
    def _classify_rest(method: str, raw_path: str, query: str) -> str | None:
        if method == "GET":
            for pat in _REST_GET_PATTERNS:
                if pat.fullmatch(raw_path):
                    return "rest-read"
            return None
        if query:
            # Write endpoints take JSON/path params, not query strings.
            return None
        if method == "PUT" and _REST_PUT_DRAFT_RE.fullmatch(raw_path):
            return "rest-draft-put"
        if method == "DELETE" and _REST_DELETE_DRAFT_RE.fullmatch(raw_path):
            return "rest-draft-delete"
        if method == "POST" and _REST_POST_REVIEW_RE.fullmatch(raw_path):
            return "rest-review"
        return None

    def check_body(self, kind: str, body: bytes) -> str | None:
        """Validate the request body for ``kind``. Return refusal text or ``None``."""
        if kind in ("rest-read", "rest-draft-delete"):
            if body:
                return f"Gerrit policy forbids a request body on {kind}"
            return None
        if kind == "git-upload":
            return None
        if kind == "rest-draft-put":
            try:
                parsed = load_json_unambiguous(body)
            except ValueError as e:
                return f"invalid JSON in Gerrit draft request: {e}"
            if not isinstance(parsed, dict):
                return "Gerrit draft request body must be a JSON object"
            return None
        if kind == "rest-review":
            return self._check_review_body(body)
        return f"unknown Gerrit operation class: {kind!r}"

    def _check_review_body(self, body: bytes) -> str | None:
        try:
            parsed = load_json_unambiguous(body)
        except ValueError as e:
            return f"invalid JSON in Gerrit review request: {e}"
        if not isinstance(parsed, dict):
            return "Gerrit review request body must be a JSON object"

        disallowed = set(parsed) - _REVIEW_ALLOWED_KEYS
        if disallowed:
            return (
                "Gerrit policy forbids publishing or modifying review fields: "
                f"{quoted_names(disallowed)}"
            )
        labels = parsed.get("labels")
        if not isinstance(labels, dict) or not labels:
            return "Gerrit review request must specify non-empty 'labels'"

        for name, value in labels.items():
            if not isinstance(name, str) or name not in self.labels:
                return f"Gerrit policy forbids voting on label {name!r}"
            if isinstance(value, bool) or not isinstance(value, int):
                return f"Gerrit label {name!r} vote must be an integer, got {value!r}"
            if value not in self.labels[name]:
                allowed = ", ".join(str(v) for v in self.labels[name])
                return (
                    f"Gerrit policy forbids {name}={value} (allowed values: {allowed})"
                )
        # Gerrit's ReviewInput.drafts defaults to DELETE (PUBLISH on older
        # servers), so an omitted field would destroy or publish drafts.
        if parsed.get("drafts") != "KEEP":
            return (
                "Gerrit policy requires drafts='KEEP' on review requests "
                f"(got {parsed.get('drafts')!r})"
            )
        return None

    def describe(self) -> str:
        """One-line summary for ``aisan explain``."""
        hosts = ", ".join((*self.rest_hosts, *self.git_hosts))
        if self.labels:
            votes = ", ".join(
                f"{k}={'|'.join(str(v) for v in vs)}"
                for k, vs in sorted(self.labels.items())
            )
        else:
            votes = "(none)"
        return f"hosts=[{hosts}] labels=[{votes}] publish=none push=false"


def _validate_host(host: str) -> str:
    h = host.strip().lower()
    if not h or "*" in h or "/" in h or ":" in h or any(c.isspace() for c in h):
        raise ValueError(f"invalid Gerrit allowlist host: {host!r}")
    return h


def _parse_proxy_target(request: web.Request) -> tuple[str, str, str] | str:
    """Validate an absolute-form plain-HTTP forward-proxy request target.

    Returns ``(host, raw_path, query)`` on success, or an error string (for 400).
    """
    if request.method == "CONNECT":
        return "sandbox Gerrit proxy refuses CONNECT tunnels"
    raw = request.raw_path
    if not raw.startswith("http://"):
        return "sandbox Gerrit proxy requires absolute-form http:// URLs"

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


def _extract_change_id(raw_path: str) -> str:
    for pat in (_REST_PUT_DRAFT_RE, _REST_DELETE_DRAFT_RE, _REST_POST_REVIEW_RE):
        if m := pat.fullmatch(raw_path):
            return m.group("cid")
    return ""


def _review_labels_for_audit(body: bytes) -> str:
    try:
        parsed = load_json_unambiguous(body)
        if isinstance(parsed, dict) and isinstance(parsed.get("labels"), dict):
            return ", ".join(f"{k}={v}" for k, v in sorted(parsed["labels"].items()))
    except ValueError:
        pass
    return ""


def _build_upstream_headers(
    request: web.Request, *, kind: str, bearer: str
) -> dict[str, str]:
    """Build sanitized upstream headers, dropping all client credentials.

    One canonical name per header (the lookup is case-insensitive). REST
    bodies are re-serialized as UTF-8 JSON, so their Content-Type is fixed
    rather than copied: a client charset could make Gerrit decode the body
    differently from the policy check.
    """
    headers: dict[str, str] = {"Authorization": f"Bearer {bearer}"}
    if kind == "git-upload":
        for name in _GIT_ALLOWED_REQUEST_HEADERS:
            if (value := request.headers.get(name)) is not None:
                headers[name] = value
    else:
        if request.method in ("PUT", "POST"):
            headers["Content-Type"] = _JSON_CONTENT_TYPE
        if accept := request.headers.get("Accept"):
            headers["Accept"] = accept
    return headers


def _canonical_body(kind: str, body: bytes) -> bytes:
    """The body to send upstream: validated REST JSON re-serialized as UTF-8.

    Forwarding the client's raw bytes would let an encoding (BOM, UTF-16)
    that ``load_json_unambiguous`` accepts reach Gerrit unchanged.
    """
    if kind not in ("rest-draft-put", "rest-review"):
        return body
    return json.dumps(
        load_json_unambiguous(body), ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")


def _refuse(status: int, message: str) -> web.Response:
    return web.Response(
        status=status,
        text=message + "\n",
        content_type="text/plain",
    )


def make_app(
    *,
    token: Callable[[], Awaitable[str]],
    policy: GerritPolicy | None = None,
    rate: RateLimit | None = None,
    transport: Transport = DIRECT,
    upstream_override: Callable[[str], str] | None = None,
) -> web.Application:
    """Build the aiohttp application for the host-side Gerrit forward proxy.

    ``upstream_override`` maps a validated target host to an upstream base URL
    (e.g. ``http://127.0.0.1:PORT``) for tests; production defaults to
    ``https://<host>``.
    """
    active_policy = policy or GerritPolicy()
    limiter = rate or RateLimit(per_minute=DEFAULT_RPM)
    gate = LogGate()

    async def handle(request: web.Request) -> web.StreamResponse:
        parsed = _parse_proxy_target(request)
        if isinstance(parsed, str):
            gate.warning(
                log,
                "gerrit proxy: refused malformed request (%s %r): %s",
                request.method,
                request.raw_path,
                parsed,
            )
            return _refuse(400, parsed)

        host, raw_path, query = parsed
        subject = f"{request.method} {host}{raw_path}"
        kind = policy_decision(
            lambda: active_policy.classify(request.method, host, raw_path, query),
            subject=subject,
        )
        if kind is None:
            gate.warning(log, "gerrit proxy: denied %s", subject)
            return _refuse(
                403,
                f"Gerrit proxy policy refused {request.method} http://{host}{raw_path}",
            )

        if not limiter.allow():
            gate.warning(log, "gerrit proxy: rate limit exceeded for %s", subject)
            return _refuse(
                429,
                "Gerrit proxy rate limit exceeded; retry shortly",
            )

        try:
            body = await read_capped_body(request)
        except ValueError as e:
            gate.warning(log, "gerrit proxy: unreadable body on %s: %s", subject, e)
            return _refuse(400, "request body could not be decoded")
        if body is None:
            gate.warning(log, "gerrit proxy: request body too large on %s", subject)
            return _refuse(413, f"request body exceeds {MAX_BODY_BYTES} bytes")

        body_error = policy_refusal(
            lambda: active_policy.check_body(kind, body), subject=subject
        )
        if body_error is not None:
            gate.warning(
                log, "gerrit proxy: body refused on %s: %s", subject, body_error
            )
            return _refuse(403, body_error)

        try:
            bearer = await token()
        except Exception as e:
            # The details (host paths, account names) stay in the host log.
            gate.warning(log, "gerrit proxy: failed to mint credential: %s", e)
            return _refuse(503, "Gerrit proxy cannot mint host credential")

        if request.method != "GET":
            cid = _extract_change_id(raw_path)
            if kind == "rest-review":
                votes = _review_labels_for_audit(body)
                log.info(
                    "gerrit audit: %s host=%s path=%s change=%s labels=[%s]",
                    request.method,
                    host,
                    raw_path,
                    cid,
                    votes,
                )
            else:
                log.info(
                    "gerrit audit: %s host=%s path=%s change=%s",
                    request.method,
                    host,
                    raw_path,
                    cid,
                )

        base = upstream_override(host) if upstream_override else f"https://{host}"
        target_str = f"{base}{raw_path}" + (f"?{query}" if query else "")
        # encoded=True preserves %2F in Gerrit project~number change IDs verbatim.
        upstream_url = URL(target_str, encoded=True)
        headers = _build_upstream_headers(request, kind=kind, bearer=bearer)

        return await forward(
            request,
            request.app[_SESSION],
            url=upstream_url,  # type: ignore[arg-type]
            body=_canonical_body(kind, body),
            headers=headers,
            refuse=_refuse,
            logger=log,
            gate=gate,
            label="gerrit",
            origin=host,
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
