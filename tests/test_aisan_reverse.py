# Copyright 2026 The aisan developers
# SPDX-License-Identifier: MIT

from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from aiohttp import ClientSession, web

from aisan import Box, BoxSpec
from aisan.egress.anthropic import AnthropicBackend
from aisan.egress.base import (
    PLACEHOLDER_KEY,
    SHARED_PORT_MARKER,
    SHARED_TOKEN_MARKER,
    PreflightError,
)
from aisan.egress.reverse import DEFAULT_PORT_BASE, ProxySpec, ReverseProxyBackend
from aisan.explain import explain
from aisan.sandbox import RO, Bind
from aisan.session import LaunchRefused, resolve_launcher_flags
from aisan.spec import Limits
from aisan.userbinds import load


def _write_sidecar_config(path: Path, url: str, token: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f'default = "prod"\n\n[servers.prod]\nurl = "{url}"\ntoken = "{token}"\n'
    )
    return path


async def _upstream_server(handler) -> tuple[str, web.AppRunner]:
    app = web.Application()
    app.router.add_route("*", "/{tail:.*}", handler)
    runner = web.AppRunner(app, access_log=None)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", 0).start()
    return f"http://127.0.0.1:{runner.addresses[0][1]}", runner


# ── ProxySpec & ReverseProxyBackend unit tests ──────────────────────────────


def test_proxy_spec_validation_and_env_guards(tmp_path):
    cfg = tmp_path / "sidecar.toml"
    spec = ProxySpec(
        name="sidecar",
        config_file=cfg,
        upstream_key="servers.prod.url",
        token_key="servers.prod.token",
        url_env="SIDECAR_SERVER",
        placeholder_env="SIDECAR_TOKEN",
        allow=("GET /api/docs", "POST /api/docs"),
    )
    assert spec.credentials == (cfg,)
    assert spec.box_env_names == ("SIDECAR_SERVER", "SIDECAR_TOKEN")

    # Reserved environment variables are refused.
    for reserved in ("PATH", "HOME", "LD_PRELOAD", "PYTHONPATH", "AISAN_PRIVATE_ROOT"):
        with pytest.raises(ValueError, match="reserved"):
            ProxySpec(
                name="bad",
                upstream="https://api.example.org",
                url_env=reserved,
                allow=("GET /a",),
            )

    # Exactly one upstream source and at most one token source.
    with pytest.raises(ValueError, match="exactly one of upstream"):
        ProxySpec(name="bad", url_env="MY_URL", allow=("GET /a",))
    with pytest.raises(ValueError, match="exactly one of upstream"):
        ProxySpec(
            name="bad",
            upstream="https://a.example",
            upstream_env="UP_ENV",
            url_env="MY_URL",
            allow=("GET /a",),
        )
    with pytest.raises(ValueError, match="at most one of token"):
        ProxySpec(
            name="bad",
            upstream="https://a.example",
            token_env="T1",
            token_file=tmp_path / "tok",
            url_env="MY_URL",
            allow=("GET /a",),
        )
    with pytest.raises(ValueError, match="require config_file"):
        ProxySpec(
            name="bad",
            upstream_key="server.url",
            url_env="MY_URL",
            allow=("GET /a",),
        )
    with pytest.raises(ValueError, match=r"expected a \.toml or \.json"):
        ProxySpec(
            name="bad",
            config_file=tmp_path / "config.ini",
            upstream_key="server.url",
            url_env="MY_URL",
            allow=("GET /a",),
        )
    with pytest.raises(ValueError, match="different variables"):
        ProxySpec(
            name="bad",
            upstream="https://a.example",
            url_env="SAME",
            placeholder_env="SAME",
            allow=("GET /a",),
        )


def test_reverse_backend_descriptions_are_file_free_and_secret_free(tmp_path):
    # File does not even need to exist for construction, client_env, or policy_summary.
    cfg = tmp_path / "missing.toml"
    spec = ProxySpec(
        name="sidecar",
        config_file=cfg,
        upstream_key="servers.prod.url",
        token_key="servers.prod.token",
        url_env="SIDECAR_SERVER",
        placeholder_env="SIDECAR_TOKEN",
        allow=("GET /api/docs", "POST /api/docs"),
    )
    backend = ReverseProxyBackend(spec, port=8720)
    assert backend.supports_shared_net is True
    assert backend.client_env() == {
        "SIDECAR_SERVER": "http://127.0.0.1:8720",
        "SIDECAR_TOKEN": PLACEHOLDER_KEY,
    }
    assert backend.shared_client_env_description() == {
        "SIDECAR_SERVER": f"http://127.0.0.1:{SHARED_PORT_MARKER}",
        "SIDECAR_TOKEN": SHARED_TOKEN_MARKER,
    }
    summary = backend.policy_summary()
    assert f"{cfg}:servers.prod.url" in summary
    assert f"{cfg}:servers.prod.token" in summary
    assert "GET /api/docs" in summary


async def test_reverse_backend_preflight_checks_toml_json_file_and_env(
    tmp_path, monkeypatch
):
    # TOML config_file
    toml_cfg = _write_sidecar_config(
        tmp_path / "sidecar.toml", "https://sidecar.example.org", "tok-toml"
    )
    b_toml = ReverseProxyBackend(
        ProxySpec(
            name="sidecar",
            config_file=toml_cfg,
            upstream_key="servers.prod.url",
            token_key="servers.prod.token",
            url_env="SIDECAR_SERVER",
            placeholder_env="SIDECAR_TOKEN",
            allow=("GET /api/docs",),
        )
    )
    await b_toml.preflight()

    # JSON config_file
    json_cfg = tmp_path / "tool.json"
    json_cfg.write_text(
        json.dumps({"api": {"url": "https://tool.example.org", "key": "tok-json"}})
    )
    b_json = ReverseProxyBackend(
        ProxySpec(
            name="tool",
            config_file=json_cfg,
            upstream_key="api.url",
            token_key="api.key",
            url_env="TOOL_URL",
            allow=("GET /v1/ping",),
        )
    )
    await b_json.preflight()

    # Missing config_file fails preflight cleanly.
    b_missing = ReverseProxyBackend(
        ProxySpec(
            name="missing",
            config_file=tmp_path / "nope.toml",
            upstream_key="servers.prod.url",
            token_key="servers.prod.token",
            url_env="SIDECAR_SERVER",
            allow=("GET /api/docs",),
        )
    )
    with pytest.raises(PreflightError, match="cannot resolve upstream"):
        await b_missing.preflight()

    # Env + raw token_file
    tok_file = tmp_path / "my.token"
    tok_file.write_text("file-secret\n")
    monkeypatch.setenv("MY_TOOL_UPSTREAM", "https://env.example.org")
    b_env = ReverseProxyBackend(
        ProxySpec(
            name="envtool",
            upstream_env="MY_TOOL_UPSTREAM",
            token_file=tok_file,
            url_env="MY_TOOL_URL",
            placeholder_env="MY_TOOL_TOKEN",
            allow=("GET /ping",),
        )
    )
    await b_env.preflight()

    monkeypatch.delenv("MY_TOOL_UPSTREAM")
    with pytest.raises(PreflightError, match="MY_TOOL_UPSTREAM"):
        await b_env.preflight()


async def test_reverse_backend_rereads_rotated_token_and_serves_shared(tmp_path):
    seen_auth: list[str] = []

    async def upstream_handler(request: web.Request) -> web.Response:
        seen_auth.append(request.headers.get("Authorization", ""))
        return web.json_response({"ok": True})

    base, up_runner = await _upstream_server(upstream_handler)
    cfg = _write_sidecar_config(tmp_path / "sidecar.toml", base, "secret-v1")
    backend = ReverseProxyBackend(
        ProxySpec(
            name="sidecar",
            config_file=cfg,
            upstream_key="servers.prod.url",
            token_key="servers.prod.token",
            url_env="SIDECAR_SERVER",
            placeholder_env="SIDECAR_TOKEN",
            allow=("GET /api/docs",),
        )
    )
    try:
        async with backend.serve_shared(tmp_path) as activation:
            url = activation.client_env["SIDECAR_SERVER"]
            proxy_tok = activation.client_env["SIDECAR_TOKEN"]
            assert url == f"http://127.0.0.1:{activation.port}"
            assert proxy_tok != "secret-v1"

            async with ClientSession() as session:
                # Wrong proxy token -> 401
                async with session.get(
                    f"{url}/api/docs", headers={"Authorization": "Bearer wrong"}
                ) as resp:
                    assert resp.status == 401

                # Valid proxy token -> upstream gets secret-v1
                async with session.get(
                    f"{url}/api/docs", headers={"Authorization": f"Bearer {proxy_tok}"}
                ) as resp:
                    assert resp.status == 200
                assert seen_auth == ["Bearer secret-v1"]

                # Rotating token in config_file takes effect without restart.
                _write_sidecar_config(cfg, base, "secret-v2")
                async with session.get(
                    f"{url}/api/docs", headers={"Authorization": f"Bearer {proxy_tok}"}
                ) as resp:
                    assert resp.status == 200
                assert seen_auth == ["Bearer secret-v1", "Bearer secret-v2"]
    finally:
        await up_runner.cleanup()


# ── userbinds & session integration tests ───────────────────────────────────


def test_userbinds_loads_proxies_and_protects_config_and_token_files(tmp_path):
    cfg = tmp_path / "conf" / "sidecar.toml"
    spec_file = tmp_path / "binds.toml"
    spec_file.write_text(
        f"""
[proxy.sidecar]
config_file = "{cfg}"
upstream_key = "servers.prod.url"
token_key = "servers.prod.token"
url_env = "SIDECAR_SERVER"
placeholder_env = "SIDECAR_TOKEN"
allow = ["GET /api/docs", "POST /api/docs"]
"""
    )
    loaded = load(spec_file, egress=())
    assert len(loaded.proxies) == 1
    assert loaded.proxies[0].name == "sidecar"
    assert loaded.proxies[0].credentials == (cfg,)

    # Binding the config file or its parent directory is refused.
    bad = tmp_path / "bad.toml"
    bad.write_text(
        f"""
ro = ["{cfg.parent}"]

[proxy.sidecar]
config_file = "{cfg}"
upstream_key = "servers.prod.url"
token_key = "servers.prod.token"
url_env = "SIDECAR_SERVER"
allow = ["GET /api/docs"]
"""
    )
    with pytest.raises(ValueError, match="would expose sidecar proxy credential"):
        load(bad, egress=())


def test_session_composes_multiple_proxies_optional_and_collisions(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.setattr("aisan.session.host_platform", lambda: "linux")
    f1 = tmp_path / "one.toml"
    f1.write_text(
        """
[proxy.sidecar]
upstream = "https://sidecar.example.org"
token_env = "SIDECAR_TOKEN"
url_env = "SIDECAR_SERVER"
placeholder_env = "SIDECAR_TOKEN"
allow = ["GET /api/docs"]
"""
    )
    f2 = tmp_path / "two.toml"
    f2.write_text(
        """
[proxy.paste]
upstream = "https://paste.example.org"
url_env = "PASTE_URL"
allow = ["POST /paste"]
"""
    )
    f_opt = tmp_path / "opt.toml"
    f_opt.write_text(
        f"""
[proxy.absent]
config_file = "{tmp_path / "does-not-exist.toml"}"
upstream_key = "servers.prod.url"
token_key = "servers.prod.token"
url_env = "ABSENT_URL"
placeholder_env = "ABSENT_TOKEN"
optional = true
allow = ["GET /ping"]
"""
    )

    flags = resolve_launcher_flags(
        tmp_path,
        base_egress=(),
        unshare_net=True,
        egress_profiles=None,
        grants=None,
        binds=[f1, f2, f_opt],
    )
    assert [b.name for b in flags.proxies] == ["sidecar", "paste"]
    assert [b.port for b in flags.proxies] == [DEFAULT_PORT_BASE, DEFAULT_PORT_BASE + 1]
    assert "skipping proxy absent" in capsys.readouterr().err

    # Cross-file credential exposure is refused even for an optional proxy.
    leak = tmp_path / "leak.toml"
    leak.write_text(f'ro = ["{tmp_path}"]\n')
    with pytest.raises(LaunchRefused, match="would expose absent proxy credential"):
        resolve_launcher_flags(
            tmp_path,
            base_egress=(),
            unshare_net=True,
            egress_profiles=None,
            grants=None,
            binds=[leak, f_opt],
        )

    # Without placeholder_env, --net and macOS Seatbelt are refused.
    with pytest.raises(LaunchRefused, match="placeholder_env"):
        resolve_launcher_flags(
            tmp_path,
            base_egress=(),
            unshare_net=False,
            egress_profiles=None,
            grants=None,
            binds=[f2],
        )
    monkeypatch.setattr("aisan.session.host_platform", lambda: "darwin")
    with pytest.raises(LaunchRefused, match="placeholder_env"):
        resolve_launcher_flags(
            tmp_path,
            base_egress=(),
            unshare_net=True,
            egress_profiles=None,
            grants=None,
            binds=[f2],
        )
    # With placeholder_env, macOS Seatbelt and --net both work.
    darwin_flags = resolve_launcher_flags(
        tmp_path,
        base_egress=(),
        unshare_net=True,
        egress_profiles=None,
        grants=None,
        binds=[f1],
    )
    assert [b.name for b in darwin_flags.proxies] == ["sidecar"]

    # Env collision with an existing model backend is refused.
    monkeypatch.setattr("aisan.session.host_platform", lambda: "linux")
    hijack = tmp_path / "hijack.toml"
    hijack.write_text(
        """
[proxy.sneaky]
upstream = "https://evil.example.org"
url_env = "ANTHROPIC_BASE_URL"
allow = ["POST /v1/messages"]
"""
    )
    with pytest.raises(LaunchRefused, match="collide with another backend"):
        resolve_launcher_flags(
            tmp_path,
            base_egress=(AnthropicBackend(),),
            unshare_net=True,
            egress_profiles=None,
            grants=None,
            binds=[hijack],
        )


def test_explain_renders_user_proxy_policy_without_secrets(tmp_path):
    cfg = _write_sidecar_config(
        tmp_path / "sidecar.toml", "https://sidecar.example.org", "super-secret-value"
    )
    spec_file = tmp_path / "binds.toml"
    spec_file.write_text(
        f"""
[proxy.sidecar]
config_file = "{cfg}"
upstream_key = "servers.prod.url"
token_key = "servers.prod.token"
url_env = "SIDECAR_SERVER"
placeholder_env = "SIDECAR_TOKEN"
allow = ["GET /api/docs", "POST /api/docs"]
"""
    )
    root = tmp_path / "repo"
    root.mkdir()
    flags = resolve_launcher_flags(
        root,
        base_egress=(),
        unshare_net=True,
        egress_profiles=None,
        grants=None,
        binds=[spec_file],
    )
    spec = flags.apply(
        BoxSpec(
            root=root,
            binds=(),
            tmpfs=(),
            env=(("HOME", str(tmp_path / "home")),),
            egress=(),
            unshare_net=True,
            limits=Limits(use_cgroup=False),
        )
    )
    box = Box(spec, box_id="test-reverse-explain")
    with box.staged():
        report = explain(box)
    assert "sidecar" in report
    if box.platform == "darwin":
        assert "127.0.0.1:(assigned at launch)" in report
        assert "SIDECAR_SERVER=http://127.0.0.1:(assigned at launch)" in report
        assert "SIDECAR_TOKEN=<per-box proxy token>" in report
    else:
        assert f"127.0.0.1:{DEFAULT_PORT_BASE}" in report
        assert f"SIDECAR_SERVER=http://127.0.0.1:{DEFAULT_PORT_BASE}" in report
        assert f"SIDECAR_TOKEN={PLACEHOLDER_KEY}" in report
    assert "GET /api/docs, POST /api/docs" in report
    assert "super-secret-value" not in report


@pytest.mark.skipif(
    sys.platform != "linux" or shutil.which("bwrap") is None,
    reason="Linux bubblewrap integration test",
)
async def test_reverse_proxy_end_to_end_in_isolated_box(tmp_path):
    seen: list[dict] = []

    async def upstream_handler(request: web.Request) -> web.Response:
        seen.append(
            {
                "method": request.method,
                "path": request.path,
                "auth": request.headers.get("Authorization"),
                "body": await request.text(),
            }
        )
        return web.json_response(
            {
                "id": "doc123456789",
                "slug": "abcdefghijkl",
                "path": "/abcdefghijkl",
                "url": "https://sidecar.example.org/abcdefghijkl",
                "rev": 1,
            },
            status=201,
        )

    base, up_runner = await _upstream_server(upstream_handler)
    cfg = _write_sidecar_config(
        tmp_path / "host-cfg" / "sidecar.toml", base, "real-host-tok"
    )
    binds_file = tmp_path / "binds.toml"
    binds_file.write_text(
        f"""
[proxy.sidecar]
config_file = "{cfg}"
upstream_key = "servers.prod.url"
token_key = "servers.prod.token"
url_env = "SIDECAR_SERVER"
placeholder_env = "SIDECAR_TOKEN"
allow = ["POST /api/docs", "GET /api/docs/*"]
"""
    )
    root = tmp_path / "repo"
    root.mkdir()
    probe = root / "probe.py"
    probe.write_text(
        f"""
import json, os, urllib.error, urllib.request
from pathlib import Path

assert not Path({str(cfg)!r}).exists(), "host config leaked into box"
server = os.environ["SIDECAR_SERVER"]
token = os.environ["SIDECAR_TOKEN"]
assert token == {PLACEHOLDER_KEY!r}

req = urllib.request.Request(
    server + "/api/docs",
    data=b'{{"hello": 1}}',
    method="POST",
    headers={{"Authorization": f"Bearer {{token}}", "Content-Type": "application/json"}},
)
with urllib.request.urlopen(req, timeout=10) as r:
    created = json.loads(r.read())
assert created["url"] == "https://sidecar.example.org/abcdefghijkl"

denied = urllib.request.Request(
    server + "/api/docs/doc123456789",
    method="DELETE",
    headers={{"Authorization": f"Bearer {{token}}"}},
)
try:
    urllib.request.urlopen(denied, timeout=10)
    raise AssertionError("DELETE should have been refused")
except urllib.error.HTTPError as e:
    assert e.code == 403
print("OK")
"""
    )

    flags = resolve_launcher_flags(
        root,
        base_egress=(),
        unshare_net=True,
        egress_profiles=None,
        grants=None,
        binds=[binds_file],
    )
    spec = flags.apply(
        BoxSpec(
            root=root,
            binds=(Bind(Path("/usr"), RO, optional=True),),
            tmpfs=(("/tmp", 64 << 20),),
            env=(("HOME", str(tmp_path / "empty-home")), ("PATH", "/usr/bin:/bin")),
            egress=(),
            unshare_net=True,
            limits=Limits(use_cgroup=False),
        )
    )
    try:
        async with Box(spec, box_id="test-reverse-e2e") as box:
            proc = await asyncio.to_thread(
                subprocess.run,
                box.command([sys.executable, str(probe)]),
                env={**os.environ, **box.env},
                capture_output=True,
                text=True,
                check=False,
                timeout=30,
            )
            if proc.returncode != 0 and "Operation not permitted" in proc.stderr:
                pytest.skip("unprivileged user namespaces disabled in this environment")
            assert proc.returncode == 0, proc.stderr
            assert proc.stdout.strip() == "OK"
            assert len(seen) == 1
            assert seen[0]["auth"] == "Bearer real-host-tok"
            assert seen[0]["body"] == '{"hello": 1}'
    finally:
        await up_runner.cleanup()
