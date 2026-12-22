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

from aiohttp import web

from ..upstream import DIRECT, Transport
from .forward import make_forward_app, validate_host
from .git import FORBIDDEN_RAW_PATH_RE, classify_git, git_request_headers
from .http import RateLimit, load_json_unambiguous, quoted_names, serve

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

DEFAULT_REST_HOSTS: tuple[str, ...] = ("chromium-review.googlesource.com",)
DEFAULT_GIT_HOSTS: tuple[str, ...] = ("chromium.googlesource.com",)
DEFAULT_LABELS: Mapping[str, tuple[int, ...]] = {"Commit-Queue": (0, 1)}
DEFAULT_RPM = 300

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

_REVIEW_ALLOWED_KEYS = frozenset({"labels", "drafts"})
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
        rest = tuple(validate_host(h) for h in self.rest_hosts)
        git = tuple(validate_host(h) for h in self.git_hosts)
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
        if not raw_path.startswith("/") or FORBIDDEN_RAW_PATH_RE.search(raw_path):
            return None

        # A self-hosted Gerrit may serve REST and git on one host, so a REST
        # miss falls through to the git rules.
        if host in self.rest_hosts and (
            kind := self._classify_rest(method, raw_path, query)
        ):
            return kind

        if host in self.git_hosts and classify_git(method, raw_path, query):
            return "git-upload"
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
    request: web.Request, kind: str, bearer: str
) -> dict[str, str]:
    """Build sanitized upstream headers, dropping all client credentials.

    One canonical name per header (the lookup is case-insensitive). REST
    bodies are re-serialized as UTF-8 JSON, so their Content-Type is fixed
    rather than copied: a client charset could make Gerrit decode the body
    differently from the policy check.
    """
    headers = {"Authorization": f"Bearer {bearer}"}
    if kind == "git-upload":
        headers.update(git_request_headers(request))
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


def _audit_detail(kind: str, raw_path: str, body: bytes) -> str:
    detail = f"change={_extract_change_id(raw_path)}"
    if kind == "rest-review":
        detail += f" labels=[{_review_labels_for_audit(body)}]"
    return detail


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
    return make_forward_app(
        title="Gerrit",
        policy=policy or GerritPolicy(),
        credential=token,
        build_headers=_build_upstream_headers,
        rate=rate or RateLimit(per_minute=DEFAULT_RPM),
        logger=log,
        transport=transport,
        upstream_override=upstream_override,
        canonical_body=_canonical_body,
        audit_detail=_audit_detail,
    )
