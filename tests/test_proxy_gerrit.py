# Copyright 2026 The aisan developers
# SPDX-License-Identifier: MIT

from __future__ import annotations

import asyncio
import json
import logging

import pytest
from aiohttp import web

from aisan.proxy.gerrit import (
    DEFAULT_RPM,
    GerritPolicy,
    make_app,
    serve,
)
from aisan.proxy.http import RateLimit


async def _token(value: str = "host-gerrit-bearer") -> str:
    return value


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
    """Send a raw HTTP/1.1 request over a UNIX domain socket and parse the response."""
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
    return status, headers, body


# ── Policy unit tests ────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("method", "host", "path", "query", "expected"),
    [
        (
            "GET",
            "chromium-review.googlesource.com",
            "/a/accounts/self",
            "",
            "rest-read",
        ),
        (
            "GET",
            "chromium-review.googlesource.com",
            "/a/changes/",
            "q=owner:self",
            "rest-read",
        ),
        (
            "GET",
            "chromium-review.googlesource.com",
            "/a/changes/7650974",
            "",
            "rest-read",
        ),
        (
            "GET",
            "chromium-review.googlesource.com",
            "/a/changes/v8%2Fv8~7650974",
            "o=ALL_REVISIONS",
            "rest-read",
        ),
        (
            "GET",
            "chromium-review.googlesource.com",
            "/a/changes/v8%2Fv8~7650974/comments",
            "",
            "rest-read",
        ),
        (
            "GET",
            "chromium-review.googlesource.com",
            "/a/changes/v8%2Fv8~7650974/drafts",
            "",
            "rest-read",
        ),
        (
            "GET",
            "chromium-review.googlesource.com",
            "/a/changes/v8%2Fv8~7650974/revisions/current/commit",
            "",
            "rest-read",
        ),
        (
            "GET",
            "chromium-review.googlesource.com",
            "/a/changes/v8%2Fv8~7650974/revisions/3/files",
            "",
            "rest-read",
        ),
        (
            "GET",
            "chromium-review.googlesource.com",
            f"/a/changes/v8%2Fv8~7650974/revisions/{'a' * 40}",
            "",
            "rest-read",
        ),
        (
            "PUT",
            "chromium-review.googlesource.com",
            "/a/changes/v8%2Fv8~7650974/revisions/current/drafts",
            "",
            "rest-draft-put",
        ),
        (
            "PUT",
            "chromium-review.googlesource.com",
            "/a/changes/v8%2Fv8~7650974/revisions/2/drafts/a1b2c3d4_e5f6",
            "",
            "rest-draft-put",
        ),
        (
            "DELETE",
            "chromium-review.googlesource.com",
            "/a/changes/v8%2Fv8~7650974/revisions/2/drafts/a1b2c3d4_e5f6",
            "",
            "rest-draft-delete",
        ),
        (
            "POST",
            "chromium-review.googlesource.com",
            "/a/changes/v8%2Fv8~7650974/revisions/2/review",
            "",
            "rest-review",
        ),
        (
            "GET",
            "chromium.googlesource.com",
            "/v8/v8/info/refs",
            "service=git-upload-pack",
            "git-upload",
        ),
        (
            "POST",
            "chromium.googlesource.com",
            "/v8/v8/git-upload-pack",
            "",
            "git-upload",
        ),
    ],
)
def test_policy_allows_expected_gerrit_and_git_endpoints(
    method, host, path, query, expected
):
    p = GerritPolicy()
    assert p.classify(method, host, path, query) == expected


@pytest.mark.parametrize(
    ("method", "host", "path", "query", "why"),
    [
        ("GET", "evil.example.com", "/a/accounts/self", "", "non-allowlisted host"),
        (
            "GET",
            "evil-review.googlesource.com",
            "/a/accounts/self",
            "",
            "exact host match only",
        ),
        (
            "GET",
            "chromium.googlesource.com",
            "/a/accounts/self",
            "",
            "REST on git host",
        ),
        (
            "GET",
            "chromium-review.googlesource.com",
            "/v8/v8/info/refs",
            "service=git-upload-pack",
            "git on REST host",
        ),
        (
            "GET",
            "chromium-review.googlesource.com",
            "/changes/1",
            "",
            "missing /a/ prefix",
        ),
        (
            "POST",
            "chromium-review.googlesource.com",
            "/a/changes/v8%2Fv8~1/submit",
            "",
            "submit forbidden",
        ),
        (
            "POST",
            "chromium-review.googlesource.com",
            "/a/changes/v8%2Fv8~1/abandon",
            "",
            "abandon forbidden",
        ),
        (
            "POST",
            "chromium-review.googlesource.com",
            "/a/changes/v8%2Fv8~1/rebase",
            "",
            "rebase forbidden",
        ),
        (
            "DELETE",
            "chromium-review.googlesource.com",
            "/a/changes/v8%2Fv8~1",
            "",
            "delete change forbidden",
        ),
        (
            "POST",
            "chromium-review.googlesource.com",
            "/a/changes/",
            "",
            "create change forbidden",
        ),
        (
            "PUT",
            "chromium-review.googlesource.com",
            "/a/accounts/self/name",
            "",
            "account write forbidden",
        ),
        (
            "GET",
            "chromium-review.googlesource.com",
            "/a/projects/v8%2Fv8",
            "",
            "projects endpoint forbidden",
        ),
        (
            "GET",
            "chromium.googlesource.com",
            "/v8/v8/info/refs",
            "service=git-receive-pack",
            "git push forbidden",
        ),
        (
            "POST",
            "chromium.googlesource.com",
            "/v8/v8/git-receive-pack",
            "",
            "git push forbidden",
        ),
        (
            "GET",
            "chromium.googlesource.com",
            "/v8/v8/info/refs",
            "service=git-upload-pack&extra=1",
            "extra query param",
        ),
        (
            "GET",
            "chromium-review.googlesource.com",
            "/a/changes/..%2Fv8~1",
            "",
            "dot-dot in change id",
        ),
        (
            "GET",
            "chromium-review.googlesource.com",
            "/a/changes/v8%2F..~1",
            "",
            "dot-dot segment",
        ),
        (
            "GET",
            "chromium-review.googlesource.com",
            "/a/changes/v8%252Fv8~1",
            "",
            "double percent encoding",
        ),
        (
            "GET",
            "chromium-review.googlesource.com",
            "/a/changes/1/../projects",
            "",
            "path traversal",
        ),
        (
            "GET",
            "chromium-review.googlesource.com",
            "/a/changes/1/%2e%2e/projects",
            "",
            "encoded traversal",
        ),
        (
            "GET",
            "chromium-review.googlesource.com",
            "/a/changes//1",
            "",
            "double slash",
        ),
        (
            "DELETE",
            "chromium-review.googlesource.com",
            "/a/changes/v8%2Fv8~1/revisions/1/drafts/..",
            "",
            "dot-dot draft id",
        ),
        (
            "PUT",
            "chromium-review.googlesource.com",
            "/a/changes/v8%2Fv8~1/revisions/1/drafts",
            "a=1",
            "query on write",
        ),
    ],
)
def test_policy_denies_forbidden_and_smuggled_paths(method, host, path, query, why):
    p = GerritPolicy()
    assert p.classify(method, host, path, query) is None, why


def test_review_body_policy_allows_only_allowlisted_labels_and_forbids_publishing():
    p = GerritPolicy()
    for vote in (0, 1):
        body = json.dumps({"labels": {"Commit-Queue": vote}, "drafts": "KEEP"})
        assert p.check_body("rest-review", body.encode()) is None

    refused_bodies = [
        # Omitted drafts: Gerrit defaults to DELETE (PUBLISH on older servers).
        b'{"labels": {"Commit-Queue": 1}}',
        b'{"labels": {"Commit-Queue": 2}, "drafts": "KEEP"}',
        b'{"labels": {"Code-Review": 1}}',
        b'{"labels": {"Commit-Queue": true}}',
        b'{"labels": {}}',
        b'{"message": "hello"}',
        b'{"labels": {"Commit-Queue": 1}, "message": "exfil"}',
        b'{"labels": {"Commit-Queue": 1}, "comments": {"a.cc": []}}',
        b'{"labels": {"Commit-Queue": 1}, "drafts": "PUBLISH"}',
        b'{"labels": {"Commit-Queue": 1}, "drafts": "PUBLISH_ALL_REVISIONS"}',
        b'{"labels": {"Commit-Queue": 1}, "ready": true}',
        b'{"labels": {"Commit-Queue": 1}, "labels": {"Code-Review": 2}}',  # duplicate key
        b'{"labels": {"Commit-Queue": NaN}}',
        b"not json",
        b"[]",
    ]
    for raw in refused_bodies:
        assert p.check_body("rest-review", raw) is not None, f"should refuse {raw!r}"


# ── End-to-end proxy wire tests ──────────────────────────────────────────────


async def test_proxy_forwards_absolute_form_strips_auth_preserves_encoded_slash(
    tmp_path, caplog
):
    seen = []

    async def upstream(request: web.Request) -> web.Response:
        seen.append(
            (
                request.method,
                request.raw_path,
                dict(request.headers),
                await request.read(),
            )
        )
        return web.Response(
            status=200,
            text=')]}\'\n{"labels": {"Commit-Queue": 1}}',
            content_type="application/json",
        )

    up_base, up_runner = await _upstream_server(upstream)
    sock = tmp_path / "gerrit.sock"
    runner = await serve(
        sock,
        make_app(token=_token, upstream_override=lambda _host: up_base),
    )
    try:
        # 1. GET with %2F in project~number preserved verbatim; client Auth/Cookie dropped.
        status, _, _ = await _raw_unix_request(
            sock,
            b"GET http://chromium-review.googlesource.com/a/changes/v8%2Fv8~7650974/comments?o=ALL HTTP/1.1\r\n"
            b"Host: chromium-review.googlesource.com\r\n"
            b"Authorization: Bearer evil-client-token\r\n"
            b"Cookie: secret=1\r\n"
            b"Connection: close\r\n\r\n",
        )
        assert status == 200
        assert seen[0][0] == "GET"
        assert seen[0][1] == "/a/changes/v8%2Fv8~7650974/comments?o=ALL"
        assert seen[0][2]["Authorization"] == "Bearer host-gerrit-bearer"
        assert "Cookie" not in seen[0][2]

        # 2. POST .../review with Commit-Queue=1 allowed and audited (without logging body).
        payload = b'{"labels": {"Commit-Queue": 1}, "drafts": "KEEP"}'
        with caplog.at_level(logging.INFO, logger="aisan.proxy.gerrit"):
            status, _, _ = await _raw_unix_request(
                sock,
                b"POST http://chromium-review.googlesource.com/a/changes/v8%2Fv8~7650974/revisions/2/review HTTP/1.1\r\n"
                b"Host: chromium-review.googlesource.com\r\n"
                b"Content-Type: application/json\r\n"
                + f"Content-Length: {len(payload)}\r\n".encode()
                + b"Connection: close\r\n\r\n"
                + payload,
            )
        assert status == 200
        assert "gerrit audit: POST" in caplog.text
        assert "labels=[Commit-Queue=1]" in caplog.text

        # 3. PUT draft allowed and audited without logging message text.
        draft_body = b'{"path": "src/a.cc", "line": 4, "message": "PRIVATE_DRAFT_TEXT"}'
        caplog.clear()
        with caplog.at_level(logging.INFO, logger="aisan.proxy.gerrit"):
            status, _, _ = await _raw_unix_request(
                sock,
                b"PUT http://chromium-review.googlesource.com/a/changes/v8%2Fv8~7650974/revisions/current/drafts HTTP/1.1\r\n"
                b"Host: chromium-review.googlesource.com\r\n"
                b"Content-Type: application/json\r\n"
                + f"Content-Length: {len(draft_body)}\r\n".encode()
                + b"Connection: close\r\n\r\n"
                + draft_body,
            )
        assert status == 200
        assert "gerrit audit: PUT" in caplog.text
        assert "PRIVATE_DRAFT_TEXT" not in caplog.text
    finally:
        await runner.cleanup()
        await up_runner.cleanup()


async def test_proxy_refuses_origin_form_connect_host_mismatch_and_bad_review(tmp_path):
    called = False

    async def upstream(_request: web.Request) -> web.Response:
        nonlocal called
        called = True
        return web.Response(status=200)

    up_base, up_runner = await _upstream_server(upstream)
    sock = tmp_path / "gerrit.sock"
    runner = await serve(
        sock,
        make_app(token=_token, upstream_override=lambda _host: up_base),
    )
    try:
        # Origin-form -> 400
        status, _, body = await _raw_unix_request(
            sock,
            b"GET /a/accounts/self HTTP/1.1\r\n"
            b"Host: chromium-review.googlesource.com\r\n"
            b"Connection: close\r\n\r\n",
        )
        assert status == 400
        assert b"absolute-form" in body

        # CONNECT -> 400
        status, _, _ = await _raw_unix_request(
            sock,
            b"CONNECT chromium-review.googlesource.com:443 HTTP/1.1\r\n"
            b"Host: chromium-review.googlesource.com:443\r\n"
            b"Connection: close\r\n\r\n",
        )
        assert status == 400

        # Host header mismatch -> 400
        status, _, body = await _raw_unix_request(
            sock,
            b"GET http://chromium-review.googlesource.com/a/accounts/self HTTP/1.1\r\n"
            b"Host: evil.example.com\r\n"
            b"Connection: close\r\n\r\n",
        )
        assert status == 400
        assert b"does not match" in body

        # Disallowed label Code-Review -> 403 with readable reason
        bad_review = b'{"labels": {"Code-Review": 1}}'
        status, _, body = await _raw_unix_request(
            sock,
            b"POST http://chromium-review.googlesource.com/a/changes/v8%2Fv8~1/revisions/1/review HTTP/1.1\r\n"
            b"Host: chromium-review.googlesource.com\r\n"
            + f"Content-Length: {len(bad_review)}\r\n".encode()
            + b"Connection: close\r\n\r\n"
            + bad_review,
        )
        assert status == 403
        assert b"Code-Review" in body

        # Publishing message -> 403
        pub = b'{"labels": {"Commit-Queue": 1}, "message": "lgtm"}'
        status, _, body = await _raw_unix_request(
            sock,
            b"POST http://chromium-review.googlesource.com/a/changes/v8%2Fv8~1/revisions/1/review HTTP/1.1\r\n"
            b"Host: chromium-review.googlesource.com\r\n"
            + f"Content-Length: {len(pub)}\r\n".encode()
            + b"Connection: close\r\n\r\n"
            + pub,
        )
        assert status == 403
        assert b"message" in body

        assert not called
    finally:
        await runner.cleanup()
        await up_runner.cleanup()


async def test_proxy_rate_limits_with_429(tmp_path):
    async def upstream(_request: web.Request) -> web.Response:
        return web.Response(status=200, text=")]}'\n{}")

    up_base, up_runner = await _upstream_server(upstream)
    sock = tmp_path / "gerrit.sock"
    runner = await serve(
        sock,
        make_app(
            token=_token,
            rate=RateLimit(per_minute=2),
            upstream_override=lambda _host: up_base,
        ),
    )
    req = (
        b"GET http://chromium-review.googlesource.com/a/accounts/self HTTP/1.1\r\n"
        b"Host: chromium-review.googlesource.com\r\n"
        b"Connection: close\r\n\r\n"
    )
    try:
        assert (await _raw_unix_request(sock, req))[0] == 200
        assert (await _raw_unix_request(sock, req))[0] == 200
        status, _, body = await _raw_unix_request(sock, req)
        assert status == 429
        assert b"rate limit" in body
        assert DEFAULT_RPM == 300
    finally:
        await runner.cleanup()
        await up_runner.cleanup()


def test_policy_falls_through_from_rest_to_git_on_a_shared_host():
    host = "gerrit.example.com"
    p = GerritPolicy(rest_hosts=(host,), git_hosts=(host,))
    assert p.classify("GET", host, "/a/accounts/self", "") == "rest-read"
    assert (
        p.classify("GET", host, "/proj/info/refs", "service=git-upload-pack")
        == "git-upload"
    )
    assert p.classify("POST", host, "/proj/git-upload-pack", "") == "git-upload"
    assert p.classify("POST", host, "/proj/git-receive-pack", "") is None


async def _proxy(tmp_path, upstream, **kw):
    up_base, up_runner = await _upstream_server(upstream)
    sock = tmp_path / "gerrit.sock"
    kw.setdefault("token", _token)
    runner = await serve(sock, make_app(upstream_override=lambda _h: up_base, **kw))
    return sock, runner, up_runner


async def test_proxy_reserializes_rest_bodies_with_a_fixed_content_type(tmp_path):
    seen = []

    async def upstream(request: web.Request) -> web.Response:
        seen.append((dict(request.headers), await request.read()))
        return web.Response(
            status=200, text=")]}'\n{}", content_type="application/json"
        )

    sock, runner, up_runner = await _proxy(tmp_path, upstream)
    payload = b'{ "drafts" : "KEEP", "labels": {"Commit-Queue": 1} }'
    try:
        status, _, _ = await _raw_unix_request(
            sock,
            b"POST http://chromium-review.googlesource.com/a/changes/1/revisions/1/review HTTP/1.1\r\n"
            b"Host: chromium-review.googlesource.com\r\n"
            b"Content-Type: application/json; charset=UTF-16BE\r\n"
            + f"Content-Length: {len(payload)}\r\n".encode()
            + b"Connection: close\r\n\r\n"
            + payload,
        )
        assert status == 200
        headers, body = seen[0]
        assert headers["Content-Type"] == "application/json; charset=utf-8"
        assert body == b'{"drafts":"KEEP","labels":{"Commit-Queue":1}}'
    finally:
        await runner.cleanup()
        await up_runner.cleanup()


async def test_proxy_forwards_gzipped_git_negotiation_as_plaintext(tmp_path):
    import gzip

    seen = []

    async def upstream(request: web.Request) -> web.Response:
        seen.append((dict(request.headers), await request.read()))
        return web.Response(status=200, body=b"0000")

    sock, runner, up_runner = await _proxy(tmp_path, upstream)
    plain = b"0032have " + b"a" * 40 + b"\n" * 64
    gz = gzip.compress(plain)
    head = (
        b"POST http://chromium.googlesource.com/v8/v8/git-upload-pack HTTP/1.1\r\n"
        b"Host: chromium.googlesource.com\r\n"
        b"Content-Type: application/x-git-upload-pack-request\r\n"
        b"git-protocol: version=2\r\n"
        b"Git-Protocol: version=1\r\n"
        b"Content-Encoding: gzip\r\n"
    )
    try:
        status, _, _ = await _raw_unix_request(
            sock,
            head
            + f"Content-Length: {len(gz)}\r\n".encode()
            + b"Connection: close\r\n\r\n"
            + gz,
        )
        assert status == 200
        headers, body = seen[0]
        assert body == plain
        assert "Content-Encoding" not in headers
        assert headers["Git-Protocol"].count("version") == 1

        bad = b"not-valid-gzip-data"
        status, _, _ = await _raw_unix_request(
            sock,
            head
            + f"Content-Length: {len(bad)}\r\n".encode()
            + b"Connection: close\r\n\r\n"
            + bad,
        )
        assert status == 400
        assert len(seen) == 1
    finally:
        await runner.cleanup()
        await up_runner.cleanup()


async def test_proxy_mint_failure_is_a_generic_503(tmp_path):
    async def upstream(_request: web.Request) -> web.Response:
        raise AssertionError("must not reach upstream")

    async def broken_token() -> str:
        raise RuntimeError("git-credential-luci failed: /home/op/.config/secret")

    sock, runner, up_runner = await _proxy(tmp_path, upstream, token=broken_token)
    try:
        status, _, body = await _raw_unix_request(
            sock,
            b"GET http://chromium-review.googlesource.com/a/accounts/self HTTP/1.1\r\n"
            b"Host: chromium-review.googlesource.com\r\n"
            b"Connection: close\r\n\r\n",
        )
        assert status == 503
        assert b"secret" not in body and b"/home" not in body
    finally:
        await runner.cleanup()
        await up_runner.cleanup()


async def test_proxy_refuses_an_empty_fragment(tmp_path):
    async def upstream(_request: web.Request) -> web.Response:
        raise AssertionError("must not reach upstream")

    sock, runner, up_runner = await _proxy(tmp_path, upstream)
    try:
        status, _, _ = await _raw_unix_request(
            sock,
            b"GET http://chromium-review.googlesource.com/a/accounts/self# HTTP/1.1\r\n"
            b"Host: chromium-review.googlesource.com\r\n"
            b"Connection: close\r\n\r\n",
        )
        assert status == 400
    finally:
        await runner.cleanup()
        await up_runner.cleanup()
