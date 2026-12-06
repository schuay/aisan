# Copyright 2026 The aisan developers
# SPDX-License-Identifier: MIT

"""Host-side generic HTTP reverse-proxy backend for declarative tool routes.

``ProxySpec`` is the file-free declarative specification loaded from a
``[proxy.<name>]`` table in a user bind spec (or built directly in Python).
``ReverseProxyBackend`` implements ``Backend`` for both isolated Linux Unix
socket relays and authenticated host-loopback TCP (``--net`` and macOS
Seatbelt, whenever ``placeholder_env`` is configured).

Host credentials never enter the box: ``config_file`` and ``token_file`` are
declared on ``Backend.credentials`` so mount guards refuse overlapping binds,
and environment credentials stay outside the box's cleared environment.
"""

from __future__ import annotations

import json
import logging
import os
import re
import tomllib
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

from ..proxy.http import MAX_BODY_BYTES, RateLimit, serve_tcp
from ..proxy.http import serve as serve_proxy
from ..proxy.reverse import (
    DEFAULT_ALLOW_HEADERS,
    DEFAULT_RPM,
    ReversePolicy,
    make_app,
    validate_allow_headers,
    validate_header_name,
)
from ..upstream import DIRECT, Transport, upstream_origin, validate_upstream
from .base import (
    _NAME_RE,
    PLACEHOLDER_KEY,
    SHARED_PORT_MARKER,
    SHARED_TOKEN_MARKER,
    Backend,
    BackendActivation,
    PreflightError,
    shared_proxy_token,
)

__all__ = [
    "DEFAULT_PORT_BASE",
    "ProxySpec",
    "ReverseProxyBackend",
]

log = logging.getLogger(__name__)

# Auto-assigned in-box loopback ports for declarative user proxies start above
# the fixed ports (8711-8717) reserved by built-in backends.
DEFAULT_PORT_BASE = 8720

_ENV_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_CONFIG_SUFFIXES = frozenset({".toml", ".json"})

# Environment variables that control process loading, sandbox boundaries, or
# interpreter/TLS plumbing may never be overwritten by a declarative proxy spec.
_RESERVED_ENV_NAMES = frozenset(
    {
        "HOME",
        "LOGNAME",
        "PATH",
        "SHELL",
        "TMPDIR",
        "TMPPREFIX",
        "USER",
    }
)
_RESERVED_ENV_PREFIXES = (
    "AISAN_",
    "DYLD_",
    "GIT_",
    "LD_",
    "NODE_",
    "PYTHON",
    "REQUESTS_",
    "SSL_",
    "XDG_",
)


def _validate_env_name(value: object, field: str, *, allow_reserved: bool) -> str:
    if not isinstance(value, str) or not _ENV_NAME_RE.fullmatch(value):
        raise ValueError(f"{field}: invalid environment variable name {value!r}")
    if not allow_reserved and (
        value in _RESERVED_ENV_NAMES or value.startswith(_RESERVED_ENV_PREFIXES)
    ):
        raise ValueError(
            f"{field}: environment variable {value!r} is reserved and may not be set by a proxy"
        )
    return value


def _validate_dotted_key(value: object, field: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{field}: expected a non-empty dotted key path")
    if any(c.isspace() or ord(c) < 32 or ord(c) == 127 for c in value):
        raise ValueError(f"{field}: invalid dotted key {value!r}")
    parts = value.split(".")
    if any(not part for part in parts):
        raise ValueError(f"{field}: empty segment in dotted key {value!r}")
    return value


def _validate_secret(value: str, where: str) -> str:
    if not value:
        raise ValueError(f"{where} is empty")
    if any(ord(c) < 32 or ord(c) == 127 for c in value):
        raise ValueError(f"{where} contains control characters")
    return value


def _read_config_value(path: Path, dotted_key: str) -> str:
    """Read a non-empty string at ``dotted_key`` from a TOML or JSON file.

    Errors name the file and key path without quoting file contents.
    """
    suffix = path.suffix.lower()
    if suffix == ".toml":
        try:
            with path.open("rb") as f:
                data: object = tomllib.load(f)
        except tomllib.TOMLDecodeError as e:
            raise ValueError(f"{path} is not valid TOML: {e}") from e
    elif suffix == ".json":
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as e:
            raise ValueError(f"{path} is not valid JSON: {e}") from e
    else:
        raise ValueError(
            f"{path}: unsupported config_file extension {path.suffix!r} (expected .toml or .json)"
        )

    cursor: object = data
    for part in dotted_key.split("."):
        if not isinstance(cursor, dict) or part not in cursor:
            raise KeyError(f"{path} has no key {dotted_key!r}")
        cursor = cursor[part]
    if not isinstance(cursor, str) or not cursor.strip():
        raise ValueError(f"{path}: key {dotted_key!r} must be a non-empty string")
    return cursor.strip()


def _read_token_file(path: Path) -> str:
    try:
        raw = path.read_text(encoding="utf-8").strip()
    except UnicodeDecodeError as e:
        raise ValueError(f"{path} is not valid UTF-8") from e
    return _validate_secret(raw, f"token_file {path}")


def _read_token_env(var: str) -> str:
    raw = os.environ.get(var, "").strip()
    if not raw:
        raise KeyError(f"host environment variable {var} is not set")
    return _validate_secret(raw, f"host environment variable {var}")


@dataclass(frozen=True)
class ProxySpec:
    """Declarative specification for one host-side HTTP reverse proxy."""

    name: str
    url_env: str
    allow: tuple[str, ...]
    upstream: str | None = None
    upstream_env: str | None = None
    upstream_key: str | None = None
    token_env: str | None = None
    token_file: Path | None = None
    token_key: str | None = None
    config_file: Path | None = None
    placeholder_env: str | None = None
    auth_header: str = "Authorization"
    auth_scheme: str = "Bearer"
    allow_headers: tuple[str, ...] = DEFAULT_ALLOW_HEADERS
    rpm: int = DEFAULT_RPM
    max_body_bytes: int = MAX_BODY_BYTES
    optional: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or _NAME_RE.fullmatch(self.name) is None:
            raise ValueError(
                f"proxy name {self.name!r} is not a safe socket-file component"
            )
        prefix = f"proxy.{self.name}"
        _validate_env_name(self.url_env, f"{prefix}.url_env", allow_reserved=False)
        if self.placeholder_env is not None:
            _validate_env_name(
                self.placeholder_env,
                f"{prefix}.placeholder_env",
                allow_reserved=False,
            )
            if self.placeholder_env == self.url_env:
                raise ValueError(
                    f"{prefix}: url_env and placeholder_env must name different variables"
                )

        upstream_sources = [
            k
            for k, v in (
                ("upstream", self.upstream),
                ("upstream_env", self.upstream_env),
                ("upstream_key", self.upstream_key),
            )
            if v is not None
        ]
        if len(upstream_sources) != 1:
            raise ValueError(
                f"{prefix}: specify exactly one of upstream, upstream_env, or upstream_key"
            )
        if self.upstream is not None:
            object.__setattr__(
                self, "upstream", validate_upstream(self.upstream, f"{prefix}.upstream")
            )
        if self.upstream_env is not None:
            _validate_env_name(
                self.upstream_env, f"{prefix}.upstream_env", allow_reserved=True
            )
        if self.upstream_key is not None:
            _validate_dotted_key(self.upstream_key, f"{prefix}.upstream_key")

        token_sources = [
            k
            for k, v in (
                ("token_env", self.token_env),
                ("token_file", self.token_file),
                ("token_key", self.token_key),
            )
            if v is not None
        ]
        if len(token_sources) > 1:
            raise ValueError(
                f"{prefix}: specify at most one of token_env, token_file, or token_key"
            )
        if self.token_env is not None:
            _validate_env_name(
                self.token_env, f"{prefix}.token_env", allow_reserved=True
            )
        if self.token_file is not None:
            if (
                not isinstance(self.token_file, Path)
                or not self.token_file.is_absolute()
            ):
                raise ValueError(f"{prefix}.token_file: path must be absolute")
        if self.token_key is not None:
            _validate_dotted_key(self.token_key, f"{prefix}.token_key")

        if self.config_file is not None:
            if (
                not isinstance(self.config_file, Path)
                or not self.config_file.is_absolute()
            ):
                raise ValueError(f"{prefix}.config_file: path must be absolute")
            if self.config_file.suffix.lower() not in _CONFIG_SUFFIXES:
                raise ValueError(
                    f"{prefix}.config_file: expected a .toml or .json file, got {self.config_file}"
                )
            if self.upstream_key is None and self.token_key is None:
                raise ValueError(
                    f"{prefix}: config_file requires upstream_key and/or token_key"
                )
        elif self.upstream_key is not None or self.token_key is not None:
            raise ValueError(
                f"{prefix}: upstream_key and token_key require config_file"
            )

        validate_header_name(self.auth_header, f"{prefix}.auth_header")
        if not isinstance(self.auth_scheme, str) or any(
            c.isspace() or ord(c) < 32 or ord(c) == 127 for c in self.auth_scheme
        ):
            raise ValueError(
                f"{prefix}.auth_scheme: invalid auth scheme {self.auth_scheme!r}"
            )
        cleaned_headers = validate_allow_headers(self.allow_headers)
        if self.auth_header.lower() in {h.lower() for h in cleaned_headers}:
            raise ValueError(
                f"{prefix}: auth_header {self.auth_header!r} may not also appear in allow_headers"
            )
        object.__setattr__(self, "allow_headers", cleaned_headers)

        if isinstance(self.rpm, bool) or not isinstance(self.rpm, int) or self.rpm <= 0:
            raise ValueError(
                f"{prefix}.rpm must be a positive integer, got {self.rpm!r}"
            )
        if not isinstance(self.optional, bool):
            raise TypeError(f"{prefix}.optional must be a boolean")

        # Validate route allowlist and body cap upfront so invalid specs fail at load.
        self.policy()

    def policy(self) -> ReversePolicy:
        return ReversePolicy.from_strings(
            self.allow,
            allow_headers=self.allow_headers,
            max_body_bytes=self.max_body_bytes,
        )

    @property
    def has_upstream_auth(self) -> bool:
        return any(
            x is not None for x in (self.token_env, self.token_file, self.token_key)
        )

    @property
    def credentials(self) -> tuple[Path, ...]:
        """Host files holding this proxy's config or credential."""
        paths: list[Path] = []
        for path in (self.config_file, self.token_file):
            if path is not None and path not in paths:
                paths.append(path)
        return tuple(paths)

    @property
    def box_env_names(self) -> tuple[str, ...]:
        """Environment variable names this proxy injects into the box."""
        if self.placeholder_env is not None:
            return (self.url_env, self.placeholder_env)
        return (self.url_env,)

    def missing_source(self) -> str | None:
        """Report an absent host file or unset env var without reading secrets."""
        if self.config_file is not None and not self.config_file.is_file():
            return f"config_file {self.config_file} not found"
        if self.token_file is not None and not self.token_file.is_file():
            return f"token_file {self.token_file} not found"
        if (
            self.upstream_env is not None
            and not os.environ.get(self.upstream_env, "").strip()
        ):
            return f"host env {self.upstream_env} not set"
        if (
            self.token_env is not None
            and not os.environ.get(self.token_env, "").strip()
        ):
            return f"host env {self.token_env} not set"
        return None


class ReverseProxyBackend(Backend):
    """Generic host-side reverse-proxy backend configured by a ``ProxySpec``."""

    def __init__(
        self,
        spec: ProxySpec,
        *,
        port: int = DEFAULT_PORT_BASE,
        transport: Transport = DIRECT,
    ) -> None:
        if (
            isinstance(port, bool)
            or not isinstance(port, int)
            or not 1 <= port <= 65535
        ):
            raise ValueError(f"proxy {spec.name}: invalid port {port!r}")
        self.spec = spec
        self.name = spec.name
        self.port = port
        self.credentials = spec.credentials
        # Authenticated host-loopback TCP requires the boxed client to present
        # a per-box token in the configured auth header.
        self.supports_shared_net = spec.placeholder_env is not None
        self.supports_direct_unix_socket = False
        self.transport = transport
        self._policy = spec.policy()

    def _resolve_upstream(self) -> str:
        spec = self.spec
        if spec.upstream is not None:
            return spec.upstream
        if spec.upstream_env is not None:
            raw = os.environ.get(spec.upstream_env, "").strip()
            if not raw:
                raise KeyError(
                    f"host environment variable {spec.upstream_env} is not set"
                )
            return validate_upstream(raw, f"{self.name} ({spec.upstream_env})")
        assert spec.config_file is not None and spec.upstream_key is not None
        raw = _read_config_value(spec.config_file, spec.upstream_key)
        return validate_upstream(
            raw, f"{self.name} ({spec.config_file}:{spec.upstream_key})"
        )

    def _load_token(self) -> str:
        spec = self.spec
        if spec.token_env is not None:
            return _read_token_env(spec.token_env)
        if spec.token_file is not None:
            return _read_token_file(spec.token_file)
        assert spec.config_file is not None and spec.token_key is not None
        return _validate_secret(
            _read_config_value(spec.config_file, spec.token_key),
            f"{spec.config_file}:{spec.token_key}",
        )

    def _token_loader(self) -> Callable[[], str] | None:
        return self._load_token if self.spec.has_upstream_auth else None

    def _upstream_fix(self) -> str:
        spec = self.spec
        if spec.upstream_env is not None:
            return f"set {spec.upstream_env} on the host"
        if spec.config_file is not None:
            return f"ensure {spec.config_file} defines {spec.upstream_key}"
        return f"check upstream URL in [proxy.{self.name}]"

    def _token_fix(self) -> str:
        spec = self.spec
        if spec.token_env is not None:
            return f"set {spec.token_env} on the host"
        if spec.token_file is not None:
            return f"create {spec.token_file} (mode 0600) with the credential"
        if spec.config_file is not None:
            return f"ensure {spec.config_file} defines {spec.token_key}"
        return f"check credential settings in [proxy.{self.name}]"

    def _client_env(self, port: int | str, token: str) -> dict[str, str]:
        env = {self.spec.url_env: f"http://127.0.0.1:{port}"}
        if self.spec.placeholder_env is not None:
            env[self.spec.placeholder_env] = token
        return env

    def client_env(self) -> dict[str, str]:
        return self._client_env(self.port, PLACEHOLDER_KEY)

    def shared_client_env_description(self) -> dict[str, str]:
        if not self.supports_shared_net:
            raise NotImplementedError(f"{self.name} does not support shared networking")
        return self._client_env(SHARED_PORT_MARKER, SHARED_TOKEN_MARKER)

    def policy_summary(self) -> str:
        spec = self.spec
        if spec.upstream is not None:
            up = upstream_origin(spec.upstream)
        elif spec.upstream_env is not None:
            up = f"${spec.upstream_env}"
        else:
            up = f"{spec.config_file}:{spec.upstream_key}"

        if spec.token_env is not None:
            auth = f"{spec.auth_header} (${spec.token_env})"
        elif spec.token_file is not None:
            auth = f"{spec.auth_header} ({spec.token_file})"
        elif spec.token_key is not None:
            auth = f"{spec.auth_header} ({spec.config_file}:{spec.token_key})"
        else:
            auth = "none"

        return f"upstream={up} auth={auth} {self._policy.describe()} rpm={spec.rpm}"

    async def preflight(self) -> None:
        try:
            self._resolve_upstream()
        except (OSError, KeyError, ValueError) as e:
            raise PreflightError(
                self.name, f"cannot resolve upstream: {e}", self._upstream_fix()
            ) from e
        if self.spec.has_upstream_auth:
            try:
                self._load_token()
            except (OSError, KeyError, ValueError) as e:
                raise PreflightError(
                    self.name, f"cannot load credential: {e}", self._token_fix()
                ) from e

    @asynccontextmanager
    async def serve(
        self, runtime_dir: Path, *, platform: str | None = None
    ) -> AsyncIterator[None]:
        del platform
        upstream = self._resolve_upstream()
        sock = self.socket_path(runtime_dir)
        sock.unlink(missing_ok=True)
        app = make_app(
            upstream=upstream,
            policy=self._policy,
            token=self._token_loader(),
            auth_header=self.spec.auth_header,
            auth_scheme=self.spec.auth_scheme,
            rate=RateLimit(per_minute=self.spec.rpm),
            transport=self.transport,
            label=self.name,
        )
        runner = await serve_proxy(sock, app)
        log.info(
            "%s proxy: listening on %s for 127.0.0.1:%d", self.name, sock, self.port
        )
        try:
            yield
        finally:
            await runner.cleanup()
            sock.unlink(missing_ok=True)

    @asynccontextmanager
    async def serve_shared(
        self, runtime_dir: Path, *, isolated: bool = False
    ) -> AsyncIterator[BackendActivation]:
        del runtime_dir, isolated
        if not self.supports_shared_net:
            raise NotImplementedError(f"{self.name} does not support shared networking")
        upstream = self._resolve_upstream()
        client_token = shared_proxy_token()
        app = make_app(
            upstream=upstream,
            policy=self._policy,
            token=self._token_loader(),
            auth_header=self.spec.auth_header,
            auth_scheme=self.spec.auth_scheme,
            client_token=client_token,
            rate=RateLimit(per_minute=self.spec.rpm),
            transport=self.transport,
            label=self.name,
        )
        runner, port = await serve_tcp(app)
        log.info("%s proxy: listening on 127.0.0.1:%d", self.name, port)
        try:
            yield BackendActivation(port, self._client_env(port, client_token))
        finally:
            await runner.cleanup()
