# Copyright 2026 The aisan developers
# SPDX-License-Identifier: MIT

from __future__ import annotations

import asyncio
import dataclasses
import json
import os
import shutil
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from aiohttp import web

from aisan import Box
from aisan.egress.base import PreflightError, credential_exposure
from aisan.egress.gerrit import PORT, GerritBackend
from aisan.egress.reapi import LUCI_STORE
from aisan.explain import explain
from aisan.presets import EGRESS_PROFILES, depot_tools_job
from aisan.presets.depot_tools_job import v8_rbe_shared_net
from aisan.proxy import relay
from aisan.session import LaunchRefused, resolve_launcher_flags


def _fake_fetch(value: str = "host-gerrit-tok"):
    async def _fetch():
        return value, datetime.now(UTC) + timedelta(minutes=30)

    return _fetch


def _run_git(cwd: Path, *args: str) -> str:
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "Test",
        "GIT_AUTHOR_EMAIL": "test@chromium.org",
        "GIT_COMMITTER_NAME": "Test",
        "GIT_COMMITTER_EMAIL": "test@chromium.org",
    }
    res = subprocess.run(
        ["git", *args],
        cwd=cwd,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    return res.stdout.strip()


def test_gerrit_backend_validates_identity_and_protects_credentials():
    host = GerritBackend(identity="host-login", fetch=_fake_fetch())
    assert host.name == "gerrit"
    assert host.port == PORT == 8717
    assert host.supports_shared_net is False
    assert host.supports_direct_unix_socket is False
    assert host.client_env() == {"V8_UTILS_GERRIT_BROKER": "http://127.0.0.1:8717"}
    assert LUCI_STORE in host.credentials

    bot = GerritBackend(
        identity="impersonate:bot@proj.iam.gserviceaccount.com",
        fetch=_fake_fetch(),
    )
    assert LUCI_STORE in bot.credentials
    assert any(
        "application_default_credentials.json" in str(p) for p in bot.credentials
    )

    with pytest.raises(ValueError, match="invalid Gerrit identity"):
        GerritBackend(identity="bogus")
    with pytest.raises(ValueError, match="service account email"):
        GerritBackend(identity="impersonate:not-an-email")
    with pytest.raises(ValueError, match="rpm"):
        GerritBackend(identity="host-login", rpm=0)


def test_gerrit_backend_refuses_combination_with_v8_rbe_shared_net(
    monkeypatch, tmp_path
):
    store = tmp_path / "chrome_infra"
    (store / "auth").mkdir(parents=True)
    monkeypatch.setattr("aisan.egress.reapi.LUCI_STORE", store)
    monkeypatch.setattr("aisan.egress.gerrit.LUCI_STORE", store)

    rbe_unsafe = v8_rbe_shared_net(tmp_path)
    gerrit_backend = GerritBackend(identity="host-login", fetch=_fake_fetch())
    hit = credential_exposure(rbe_unsafe.binds, (gerrit_backend,))
    assert hit is not None
    assert hit[1] is gerrit_backend


def test_gerrit_egress_profile_refuses_shared_net_and_darwin(monkeypatch, tmp_path):
    assert "gerrit" in EGRESS_PROFILES

    monkeypatch.setattr("aisan.session.host_platform", lambda: "linux")
    with pytest.raises(LaunchRefused, match="cannot be used with --net"):
        resolve_launcher_flags(
            tmp_path,
            base_egress=(),
            unshare_net=False,
            egress_profiles=["gerrit"],
            grants=None,
            binds=None,
        )

    flags = resolve_launcher_flags(
        tmp_path,
        base_egress=(),
        unshare_net=True,
        egress_profiles=["gerrit"],
        grants=None,
        binds=None,
    )
    assert [b.name for b in flags.profiles[0][1].backends] == ["gerrit"]

    monkeypatch.setattr("aisan.session.host_platform", lambda: "darwin")
    with pytest.raises(LaunchRefused, match="macOS Seatbelt"):
        resolve_launcher_flags(
            tmp_path,
            base_egress=(),
            unshare_net=True,
            egress_profiles=["gerrit"],
            grants=None,
            binds=None,
        )


def test_explain_prints_gerrit_policy_and_env(tmp_path):
    dt = tmp_path / "depot_tools"
    dt.mkdir()
    (dt / ".git_cl_description_backup").touch()
    backend = GerritBackend(
        identity="impersonate:v8-bot@proj.iam.gserviceaccount.com",
        fetch=_fake_fetch(),
    )
    spec = depot_tools_job(
        tmp_path, egress=(backend,), unshare_net=True, depot_tools=dt, platform="linux"
    )
    box = Box(spec, box_id=str(tmp_path / "job"), platform="linux")
    with box.staged():
        report = explain(box, argv=False)
    assert "V8_UTILS_GERRIT_BROKER=http://127.0.0.1:8717" in report
    assert "identity=impersonate:v8-bot@proj.iam.gserviceaccount.com" in report
    assert "labels=[Commit-Queue=0|1]" in report
    assert "publish=none push=false" in report


async def test_preflight_surfaces_actionable_fix_and_records_refused():
    async def broken():
        raise RuntimeError("not logged in")

    backend = GerritBackend(identity="host-login", fetch=broken)
    with pytest.raises(PreflightError) as exc:
        await backend.preflight()
    assert exc.value.fix == "git-credential-luci login"
    assert isinstance(backend.refused, RuntimeError)


async def test_concurrent_first_requests_mint_gerrit_token_once():
    calls = 0

    async def counting_fetch():
        nonlocal calls
        calls += 1
        await asyncio.sleep(0.02)
        return "tok", datetime.now(UTC) + timedelta(minutes=30)

    backend = GerritBackend(identity="host-login", fetch=counting_fetch)
    tokens = await asyncio.gather(*[backend._token() for _ in range(15)])
    assert tokens == ["tok"] * 15
    assert calls == 1


async def test_end_to_end_relay_with_real_git_fetch_and_gerrit_rest(tmp_path):
    """Serve GerritBackend on a Unix socket behind aisan's TCP relay and drive
    real `git fetch` + HTTP REST requests through it."""
    if not shutil.which("git"):
        pytest.skip("git not installed")

    # 1. Seed a real bare git repo served via `git http-backend` on the upstream.
    git_root = tmp_path / "gitroot"
    bare = git_root / "v8" / "v8"
    bare.parent.mkdir(parents=True)
    _run_git(bare.parent, "init", "--bare", str(bare))

    seed = tmp_path / "seed"
    seed.mkdir()
    _run_git(seed, "init")
    (seed / "cl.txt").write_text("patchset content\n")
    _run_git(seed, "add", "cl.txt")
    _run_git(seed, "commit", "-m", "Test CL")
    expected_sha = _run_git(seed, "rev-parse", "HEAD")
    _run_git(seed, "push", str(bare), "HEAD:refs/changes/74/7650974/2")

    upstream_seen: list[tuple[str, str, str]] = []

    async def fake_upstream(request: web.Request) -> web.Response:
        auth = request.headers.get("Authorization", "")
        upstream_seen.append((request.method, request.raw_path, auth))
        body = await request.read()

        if request.raw_path.startswith("/v8/v8/"):
            env = {
                "PATH": os.environ.get("PATH", ""),
                "GIT_PROJECT_ROOT": str(git_root),
                "GIT_HTTP_EXPORT_ALL": "1",
                "REQUEST_METHOD": request.method,
                "PATH_INFO": request.path,
                "QUERY_STRING": request.query_string,
                "CONTENT_LENGTH": str(len(body)),
                "CONTENT_TYPE": request.headers.get("Content-Type", ""),
                "REMOTE_ADDR": "127.0.0.1",
            }
            if gp := request.headers.get("Git-Protocol"):
                env["HTTP_GIT_PROTOCOL"] = gp
            proc = await asyncio.to_thread(
                subprocess.run,
                ["git", "http-backend"],
                input=body,
                env=env,
                capture_output=True,
                check=True,
            )
            raw = proc.stdout
            sep = b"\r\n\r\n" if b"\r\n\r\n" in raw else b"\n\n"
            head_bytes, resp_body = raw.split(sep, 1)
            status = 200
            headers = {}
            for line in head_bytes.decode("latin1").splitlines():
                if ":" in line:
                    k, v = line.split(":", 1)
                    if k.strip().lower() == "status":
                        status = int(v.strip().split()[0])
                    else:
                        headers[k.strip()] = v.strip()
            return web.Response(status=status, body=resp_body, headers=headers)

        if request.raw_path == "/a/accounts/self":
            return web.Response(
                text=")]}'\n"
                + json.dumps({"_account_id": 1, "email": "bot@chromium.org"}),
                content_type="application/json",
            )
        if request.raw_path.endswith("/review"):
            return web.Response(
                text=")]}'\n" + json.dumps({"labels": {"Commit-Queue": 1}}),
                content_type="application/json",
            )
        return web.Response(status=404, text="not found")

    up_app = web.Application()
    up_app.router.add_route("*", "/{tail:.*}", fake_upstream)
    up_runner = web.AppRunner(up_app, access_log=None)
    await up_runner.setup()
    await web.TCPSite(up_runner, "127.0.0.1", 0).start()
    up_base = f"http://127.0.0.1:{up_runner.addresses[0][1]}"

    rt = tmp_path / "rt"
    rt.mkdir()
    backend = GerritBackend(
        identity="host-login",
        fetch=_fake_fetch("host-secret-token"),
        upstream_override=lambda _host: up_base,
    )

    client = tmp_path / "client"
    client.mkdir()
    _run_git(client, "init")

    async with backend.serve(rt):
        sock = backend.socket_path(rt)
        tcp_server = await relay.serve(sock, 0)
        proxy_port = tcp_server.sockets[0].getsockname()[1]
        proxy_url = f"http://127.0.0.1:{proxy_port}"
        try:
            # Real `git fetch` through the relay + GerritBackend -> git http-backend.
            res = await asyncio.to_thread(
                subprocess.run,
                [
                    "git",
                    "-c",
                    f"http.proxy={proxy_url}",
                    "-c",
                    "http.cookiefile=",
                    "-c",
                    "credential.helper=",
                    "fetch",
                    "http://chromium.googlesource.com/v8/v8",
                    "refs/changes/74/7650974/2",
                ],
                cwd=client,
                capture_output=True,
                text=True,
                check=False,
            )
            assert res.returncode == 0, res.stderr
            assert _run_git(client, "rev-parse", "FETCH_HEAD") == expected_sha
            assert _run_git(client, "show", "FETCH_HEAD:cl.txt") == "patchset content"

            # Real `git push` through the relay MUST be refused (403).
            push = await asyncio.to_thread(
                subprocess.run,
                [
                    "git",
                    "-c",
                    f"http.proxy={proxy_url}",
                    "-c",
                    "http.cookiefile=",
                    "-c",
                    "credential.helper=",
                    "push",
                    "http://chromium.googlesource.com/v8/v8",
                    "FETCH_HEAD:refs/for/main",
                ],
                cwd=client,
                capture_output=True,
                text=True,
                check=False,
            )
            assert push.returncode != 0
            assert "403" in push.stderr

            # Every upstream call carried the host-minted bearer token.
            assert upstream_seen
            assert all(
                auth == "Bearer host-secret-token" for _, _, auth in upstream_seen
            )
        finally:
            tcp_server.close()
            await tcp_server.wait_closed()
            await up_runner.cleanup()


@pytest.mark.skipif(shutil.which("bwrap") is None, reason="bubblewrap not installed")
async def test_bwrap_box_sees_broker_env_and_holds_no_luci_credentials(tmp_path):
    backend = GerritBackend(identity="host-login", fetch=_fake_fetch())
    spec = depot_tools_job(
        tmp_path, egress=(backend,), unshare_net=True, depot_tools=None
    )
    spec = dataclasses.replace(
        spec, limits=dataclasses.replace(spec.limits, use_cgroup=False)
    )
    box = Box(spec, box_id=str(tmp_path / "job"))
    async with box:
        argv = box.command(
            [
                "/usr/bin/sh",
                "-c",
                (
                    "printf '%s\\n' \"$V8_UTILS_GERRIT_BROKER\"; "
                    "test ! -e ~/.config/chrome_infra && echo NO_LUCI"
                ),
            ]
        )
        r = await asyncio.to_thread(
            subprocess.run,
            argv,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
    assert r.returncode == 0, f"OUT={r.stdout!r} ERR={r.stderr!r}"
    lines = r.stdout.strip().splitlines()
    assert lines == ["http://127.0.0.1:8717", "NO_LUCI"]
