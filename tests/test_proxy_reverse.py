# Copyright 2026 The aisan developers
# SPDX-License-Identifier: MIT

from __future__ import annotations

import asyncio
import json

import pytest
from aiohttp import web

from aisan.proxy.http import RateLimit
from aisan.proxy.reverse import (
    ReversePolicy,
    RouteRule,
    make_app,
    serve,
)


async def _upstream_server(handler) -> tuple[str, web.AppRunner]:
    app = web.Application()
    app.router.add_route("*", "/{tail:.*}", handler)
    runner = web.AppRunner(app, access_log=None)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", 0).start()
    return f"http://127.0.0.1:{runner.addresses[0][1]}", runner


async def _raw_unix_request(
    sock_path, raw_http: bytes
) -> tuple[int, dict[str, str], bytes]:
    reader, writer = await asyncio.open_unix_connection(str(sock_path))
    try:
        writer.write(raw_http)
        await writer.drain()
        raw = await reader.read()
    finally:
        writer.close()
        await writer.wait_closed()
    head, _, body = raw.partition(b"\r\n\r\n")
    lines = head.decode("latin1").splitlines()
    status = int(lines[0].split()[1])
    headers: dict[str, str] = {}
    for line in lines[1:]:
        if ":" in line:
            k, v = line.split(":", 1)
            headers[k.strip().lower()] = v.strip()
    if headers.get("transfer-encoding", "").lower() == "chunked":
        decoded = bytearray()
        cursor = body
        while cursor:
            size_line, _, rest = cursor.partition(b"\r\n")
            size = int(size_line.split(b";", 1)[0], 16)
            if size == 0:
                break
            decoded.extend(rest[:size])
            cursor = rest[size + 2 :]
        body = bytes(decoded)
    return status, headers, body


# ── Policy unit tests ────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("rule", "method", "path", "expected"),
    [
        ("GET /", "GET", "/", True),
        ("GET /", "GET", "/a", False),
        ("GET /api/docs", "GET", "/api/docs", True),
        ("GET /api/docs", "POST", "/api/docs", False),
        ("GET /api/docs", "GET", "/api/docs/", False),
        ("GET /api/docs/*", "GET", "/api/docs/abc123", True),
        ("GET /api/docs/*", "GET", "/api/docs", False),
        ("GET /api/docs/*", "GET", "/api/docs/abc/extra", False),
        ("GET /api/docs/*", "GET", "/api/docs/..", False),
        ("GET /api/docs/*", "GET", "/api/docs/.", False),
        ("GET /api/docs/*", "GET", "/api/docs/%2e%2e", False),
        ("GET /api/docs/*", "GET", "/api/docs/%252e%252e", False),
        ("GET /api/docs/*", "GET", "/api/docs/a%5cb", False),
        ("GET /api/docs/*", "GET", "/api/docs/a%00b", False),
        ("GET /api/docs/*", "GET", "/api//docs/abc", False),
        ("GET /api/**", "GET", "/api/a", True),
        ("GET /api/**", "GET", "/api/a/b/c", True),
        ("GET /api/**", "GET", "/api", False),
        ("GET /api/**", "GET", "/api/a/../b", False),
        ("GET /api/**", "GET", "/api/a/./b", False),
        ("POST /api/docs", "POST", "/api/docs", True),
        ("PUT /api/docs/*", "PUT", "/api/docs/doc1", True),
        ("DELETE /api/docs/*", "DELETE", "/api/docs/doc1", True),
    ],
)
def test_reverse_policy_matching(rule, method, path, expected):
    policy = ReversePolicy.from_strings([rule])
    assert policy.permits(method, path) is expected


@pytest.mark.parametrize(
    "bad_rule",
    [
        "",
        "GET",
        "GET /a /b",
        " get /api",
        "get /api",
        "CONNECT /api",
        "TRACE /api",
        "GET api/docs",
        "GET /api//docs",
        "GET /api/../docs",
        "GET /api/./docs",
        "GET /api/foo*",
        "GET /api/**/docs",
        "GET /api/docs?x=1",
        "GET /api/docs#frag",
        "GET /api/%2f",
        "GET /api\\docs",
    ],
)
def test_route_rule_rejects_malformed_patterns(bad_rule):
    with pytest.raises(ValueError):
        RouteRule.parse(bad_rule)


def test_reverse_policy_rejects_empty_rules_and_forbidden_headers():
    with pytest.raises(ValueError, match="at least one"):
        ReversePolicy.from_strings([])
    with pytest.raises(ValueError, match="max_body_bytes"):
        ReversePolicy.from_strings(["GET /a"], max_body_bytes=0)
    for bad in (
        "Authorization",
        "Cookie",
        "Host",
        "Content-Encoding",
        "Transfer-Encoding",
        "Proxy-Authorization",
        "X-Forwarded-For",
    ):
        with pytest.raises(ValueError, match="may not be forwarded"):
            ReversePolicy.from_strings(["GET /a"], allow_headers=(bad,))


# ── Live proxy tests ─────────────────────────────────────────────────────────


async def test_reverse_proxy_forwards_allowed_routes_and_replaces_credentials(tmp_path):
    seen: list[dict] = []

    async def upstream_handler(request: web.Request) -> web.Response:
        body = await request.read()
        seen.append(
            {
                "method": request.method,
                "path": request.rel_url.raw_path,
                "query": request.rel_url.raw_query_string,
                "auth": request.headers.get("Authorization"),
                "cookie": request.headers.get("Cookie"),
                "evil": request.headers.get("X-Evil"),
                "content_type": request.headers.get("Content-Type"),
                "content_length": request.headers.get("Content-Length"),
                "transfer_encoding": request.headers.get("Transfer-Encoding"),
                "body": body.decode("utf-8"),
            }
        )
        return web.json_response({"ok": True, "path": request.rel_url.raw_path})

    base, up_runner = await _upstream_server(upstream_handler)
    sock = tmp_path / "reverse.sock"
    policy = ReversePolicy.from_strings(
        ["GET /api/docs", "GET /api/docs/*", "POST /api/docs", "PUT /api/docs/*"]
    )
    app = make_app(
        upstream=f"{base}/sub",
        policy=policy,
        token=lambda: "real-host-secret",
        label="sidecar",
    )
    proxy_runner = await serve(sock, app)
    try:
        payload = json.dumps({"title": "demo"}).encode()
        status, _, body = await _raw_unix_request(
            sock,
            (
                b"POST /api/docs HTTP/1.1\r\n"
                b"Host: 127.0.0.1:8720\r\n"
                b"Authorization: Bearer aisan-placeholder-not-a-credential\r\n"
                b"Cookie: session=stolen\r\n"
                b"X-Evil: smuggled\r\n"
                b"Content-Type: application/json\r\n"
                + f"Content-Length: {len(payload)}\r\n".encode()
                + b"Connection: close\r\n\r\n"
                + payload
            ),
        )
        assert status == 200
        assert json.loads(body) == {"ok": True, "path": "/sub/api/docs"}
        assert len(seen) == 1
        assert seen[0]["auth"] == "Bearer real-host-secret"
        assert seen[0]["cookie"] is None
        assert seen[0]["evil"] is None
        assert seen[0]["content_type"] == "application/json"
        assert seen[0]["content_length"] == str(len(payload))
        assert seen[0]["transfer_encoding"] is None
        assert seen[0]["body"] == '{"title": "demo"}'

        # Query strings are preserved on allowed GET routes.
        status, _, _ = await _raw_unix_request(
            sock,
            b"GET /api/docs/abc123?rev=2 HTTP/1.1\r\nHost: 127.0.0.1:8720\r\nConnection: close\r\n\r\n",
        )
        assert status == 200
        assert seen[-1]["path"] == "/sub/api/docs/abc123"
        assert seen[-1]["query"] == "rev=2"

        # Disallowed method / path never reach upstream.
        count_before = len(seen)
        status, _, body = await _raw_unix_request(
            sock,
            b"DELETE /api/docs/abc123 HTTP/1.1\r\nHost: 127.0.0.1:8720\r\nConnection: close\r\n\r\n",
        )
        assert status == 403
        assert "refused" in json.loads(body)["error"]
        assert len(seen) == count_before

        # Traversal and non-origin-form requests are refused.
        for req, expected_status in (
            (
                b"GET /api/docs/%2e%2e/secret HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
                403,
            ),
            (
                b"CONNECT example.com:443 HTTP/1.1\r\nHost: example.com:443\r\nConnection: close\r\n\r\n",
                400,
            ),
            (
                b"GET http://evil.example/api/docs HTTP/1.1\r\nHost: evil.example\r\nConnection: close\r\n\r\n",
                400,
            ),
        ):
            status, _, _ = await _raw_unix_request(sock, req)
            assert status == expected_status
        assert len(seen) == count_before
    finally:
        await proxy_runner.cleanup()
        await up_runner.cleanup()


async def test_reverse_proxy_shared_mode_enforces_client_token_and_custom_header(
    tmp_path,
):
    seen_headers: list[dict[str, str]] = []

    async def upstream_handler(request: web.Request) -> web.Response:
        seen_headers.append(dict(request.headers))
        return web.json_response({"ok": True})

    base, up_runner = await _upstream_server(upstream_handler)
    sock = tmp_path / "shared.sock"
    app = make_app(
        upstream=base,
        policy=ReversePolicy.from_strings(["GET /items"]),
        token=lambda: "host-api-key",
        auth_header="X-API-Key",
        auth_scheme="",
        client_token="per-box-secret",
        label="myapi",
    )
    proxy_runner = await serve(sock, app)
    try:
        # Missing or wrong proxy token is rejected with 401 even on disallowed paths.
        for header_line in (b"", b"X-API-Key: wrong\r\n"):
            status, _, _ = await _raw_unix_request(
                sock,
                b"GET /secret HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                + header_line
                + b"Connection: close\r\n\r\n",
            )
            assert status == 401
        assert not seen_headers

        # Matching proxy token is swapped for the real upstream key.
        status, _, _ = await _raw_unix_request(
            sock,
            b"GET /items HTTP/1.1\r\nHost: 127.0.0.1\r\nX-API-Key: per-box-secret\r\nConnection: close\r\n\r\n",
        )
        assert status == 200
        assert seen_headers[0]["X-API-Key"] == "host-api-key"
    finally:
        await proxy_runner.cleanup()
        await up_runner.cleanup()


async def test_reverse_proxy_refuses_redirects_oversize_rate_limit_and_bad_cred(
    tmp_path,
):
    async def upstream_handler(request: web.Request) -> web.Response:
        if request.path == "/redir":
            return web.Response(
                status=302, headers={"Location": "https://evil.example"}
            )
        return web.json_response({"ok": True})

    base, up_runner = await _upstream_server(upstream_handler)
    sock = tmp_path / "limits.sock"
    fail_token = False

    def load_token() -> str:
        if fail_token:
            raise OSError("/secret/host/path unreadable")
        return "tok"

    app = make_app(
        upstream=base,
        policy=ReversePolicy.from_strings(
            ["GET /redir", "POST /push", "GET /ping"], max_body_bytes=16
        ),
        token=load_token,
        rate=RateLimit(per_minute=3),
        label="tool",
    )
    proxy_runner = await serve(sock, app)
    try:
        # Redirects are refused with 502.
        status, _, _ = await _raw_unix_request(
            sock,
            b"GET /redir HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
        )
        assert status == 502

        # Oversized body is refused with 413.
        big = b"x" * 32
        status, _, _ = await _raw_unix_request(
            sock,
            b"POST /push HTTP/1.1\r\nHost: 127.0.0.1\r\n"
            + f"Content-Length: {len(big)}\r\n".encode()
            + b"Connection: close\r\n\r\n"
            + big,
        )
        assert status == 413

        # Credential error returns 503 without leaking host path.
        fail_token = True
        status, _, body = await _raw_unix_request(
            sock,
            b"GET /ping HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
        )
        assert status == 503
        assert b"/secret/host/path" not in body

        # Rate limit trips on the 4th request.
        status, _, _ = await _raw_unix_request(
            sock,
            b"GET /ping HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
        )
        assert status == 429
    finally:
        await proxy_runner.cleanup()
        await up_runner.cleanup()
