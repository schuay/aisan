# Copyright 2026 The aisan developers
# SPDX-License-Identifier: MIT

from __future__ import annotations

import asyncio
import base64
import dataclasses
import json
import os
import shutil
import subprocess
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import pytest
from aiohttp import web
from conftest import needs_seatbelt

from aisan import Box
from aisan.egress import known_credential_paths
from aisan.egress.anthropic import AnthropicBackend
from aisan.egress.base import PreflightError
from aisan.egress.github import GitHubBackend, default_credentials, repo_from_url
from aisan.egress.github_ssh import GitHubSSHBackend
from aisan.explain import explain
from aisan.gitbinds import append_git_config, origin_url
from aisan.presets import EGRESS_PROFILES, claude_code, depot_tools_job
from aisan.proxy import relay
from aisan.proxy.git import classify_git
from aisan.proxy.github import GitHubPolicy
from aisan.session import LaunchRefused, resolve_launcher_flags

TOKEN = "github_pat_test"
BASIC = "Basic " + base64.b64encode(f"x-access-token:{TOKEN}".encode()).decode()
IDENTITY = {
    "GIT_AUTHOR_NAME": "Test",
    "GIT_AUTHOR_EMAIL": "test@example.com",
    "GIT_COMMITTER_NAME": "Test",
    "GIT_COMMITTER_EMAIL": "test@example.com",
}


def _env(entries=()) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env |= IDENTITY | {
        "GIT_CONFIG_GLOBAL": "/dev/null",
        "GIT_CONFIG_SYSTEM": "/dev/null",
        "GIT_TERMINAL_PROMPT": "0",
    }
    append_git_config(env, entries)
    return env


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=cwd, env=_env(), check=True, capture_output=True, text=True
    ).stdout.strip()


def _commit(repo: Path, name: str, data: bytes) -> str:
    (repo / name).write_bytes(data)
    _git(repo, "add", name)
    _git(repo, "commit", "-qm", name)
    return _git(repo, "rev-parse", "HEAD")


@asynccontextmanager
async def _github(root: Path, seen: list[str | None]):
    """Serve the bare repositories below ``root`` with ``git http-backend``."""

    async def handle(request: web.Request) -> web.Response:
        seen.append(request.headers.get("Authorization"))
        body = await request.read()
        env = _env() | {
            "GIT_PROJECT_ROOT": str(root),
            "GIT_HTTP_EXPORT_ALL": "1",
            "REQUEST_METHOD": request.method,
            "PATH_INFO": request.path,
            "QUERY_STRING": request.query_string,
            "CONTENT_LENGTH": str(len(body)),
            "CONTENT_TYPE": request.headers.get("Content-Type", ""),
            "GIT_PROTOCOL": request.headers.get("Git-Protocol", ""),
        }
        proc = await asyncio.to_thread(
            subprocess.run,
            ["git", "http-backend"],
            input=body,
            env=env,
            capture_output=True,
            check=True,
        )
        head, _, payload = proc.stdout.partition(b"\r\n\r\n")
        headers = dict(line.split(": ", 1) for line in head.decode().splitlines())
        status = int(headers.pop("Status", "200").split()[0])
        return web.Response(status=status, body=payload, headers=headers)

    app = web.Application(client_max_size=64 << 20)
    app.router.add_route("*", "/{tail:.*}", handle)
    runner = web.AppRunner(app, access_log=None)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", 0).start()
    try:
        yield f"http://127.0.0.1:{runner.addresses[0][1]}"
    finally:
        await runner.cleanup()


@pytest.fixture
def token_file(tmp_path) -> Path:
    path = tmp_path / "github-token"
    path.write_text(TOKEN + "\n")
    return path


@pytest.fixture
def repos(tmp_path) -> tuple[Path, Path, Path]:
    """A server root, its bare ``me/proj.git``, and a clone with an SSH remote."""
    root = tmp_path / "srv"
    bare = root / "me" / "proj.git"
    bare.mkdir(parents=True)
    _git(bare, "init", "-q", "--bare", "-b", "main")
    _git(bare, "config", "http.receivepack", "true")
    work = tmp_path / "work"
    work.mkdir()
    _git(work, "init", "-q", "-b", "main")
    _commit(work, "seed", b"seed")
    _git(work, "push", "-q", str(bare), "main")
    _git(work, "remote", "add", "origin", "git@github.com:me/proj.git")
    return root, bare, work


@pytest.mark.parametrize(
    ("url", "repo"),
    [
        ("git@github.com:me/proj.git", "me/proj.git"),
        ("ssh://git@github.com/me/proj", "me/proj"),
        ("https://github.com/me/proj.git/", "me/proj.git"),
        ("https://user:pw@github.com/me/proj", "me/proj"),
        ("https://github.com.evil.example/me/proj", None),
        ("https://evil.example/github.com/me/proj", None),
        ("git@gitlab.com:me/proj.git", None),
        ("https://github.com/me", None),
        ("https://github.com/me/proj/extra", None),
    ],
)
def test_repo_from_url(url, repo):
    assert repo_from_url(url) == repo


@pytest.mark.parametrize("push", [False, True])
def test_policy_gates_push_and_repository(push):
    policy = GitHubPolicy(("Me/Proj.git",), push=push)

    def check(method, path, query="", host="github.com"):
        return policy.classify(method, host, path, query)

    fetch = "service=git-upload-pack"
    receive = "service=git-receive-pack"
    for repo in ("/me/proj", "/me/proj.git", "/ME/Proj.git"):
        assert check("GET", f"{repo}/info/refs", fetch) == "git-upload-pack"
        assert check("POST", f"{repo}/git-upload-pack") == "git-upload-pack"
        expected = "git-receive-pack" if push else None
        assert check("GET", f"{repo}/info/refs", receive) == expected
        assert check("POST", f"{repo}/git-receive-pack") == expected

    for path in (
        "/me/other/info/refs",
        "/me/proj/../other/info/refs",
        "/me/proj%2F..%2Fother/info/refs",
        "/x/me/proj/info/refs",
        "/me/proj//info/refs",
        "/me/proj/info/refs/",
    ):
        assert check("GET", path, fetch) is None, path
    assert check("GET", "/me/proj/info/refs", fetch, host="api.github.com") is None
    assert check("GET", "/me/proj/info/refs", f"{fetch}&x=1") is None
    assert check("GET", "/me/proj/info/refs") is None
    assert check("GET", "/me/proj/git-upload-pack") is None
    assert check("POST", "/me/proj/info/refs", fetch) is None
    assert check("POST", "/me/proj/git-upload-pack", "x=1") is None
    assert check("POST", "/me/proj.git/info/lfs/objects/batch") is None


def test_shared_git_matcher_refuses_push_by_default():
    assert classify_git("POST", "/a/b/git-receive-pack", "") is None
    assert classify_git("GET", "/a/b/info/refs", "service=git-receive-pack") is None


@pytest.mark.parametrize("repos", [(), ("proj",), ("me/*",), ("me/proj/x",)])
def test_policy_rejects_invalid_repositories(repos):
    with pytest.raises(ValueError, match="repository"):
        GitHubPolicy(repos)


def test_profiles_use_origin_and_need_isolation(monkeypatch, repos, tmp_path):
    _, _, work = repos
    monkeypatch.setattr("aisan.session.host_platform", lambda: "linux")

    (fetch,) = EGRESS_PROFILES["github"](work).backends
    (push,) = EGRESS_PROFILES["github-push"](work).backends
    assert "repos=[me/proj] push=false" in fetch.policy_summary()
    assert "repos=[me/proj] push=true" in push.policy_summary()

    linked = tmp_path / "linked"
    _git(work, "worktree", "add", "-q", str(linked))
    assert origin_url(linked) == "git@github.com:me/proj.git"

    with pytest.raises(LaunchRefused, match="cannot be used with --net"):
        resolve_launcher_flags(
            work,
            base_egress=(),
            unshare_net=False,
            egress_profiles=["github"],
            grants=None,
            binds=None,
        )

    _git(work, "remote", "set-url", "origin", "git@gitlab.com:me/proj.git")
    assert not EGRESS_PROFILES["github"](work)
    assert not EGRESS_PROFILES["github"](tmp_path)


def test_default_token_file_is_a_known_credential(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    assert default_credentials() == tmp_path / "aisan" / "github-token"
    assert default_credentials() in known_credential_paths()


async def test_only_push_requires_a_token(tmp_path):
    missing = tmp_path / "missing"
    await GitHubBackend(("me/proj",), token_file=missing).preflight()
    with pytest.raises(PreflightError, match="cannot read the GitHub token"):
        await GitHubBackend(("me/proj",), push=True, token_file=missing).preflight()


def _spec(root: Path, backend: GitHubBackend | GitHubSSHBackend):
    spec = depot_tools_job(
        root, egress=(backend,), unshare_net=True, depot_tools=None, platform="linux"
    )
    return dataclasses.replace(
        spec, limits=dataclasses.replace(spec.limits, use_cgroup=False)
    )


def test_box_keeps_preset_git_config(repos, token_file):
    backend = GitHubBackend(("me/proj",), token_file=token_file)
    box = Box(_spec(repos[2], backend), box_id=str(repos[2]), platform="linux")
    env = box.env
    count = int(env["GIT_CONFIG_COUNT"])
    entries = [
        (env[f"GIT_CONFIG_KEY_{i}"], env[f"GIT_CONFIG_VALUE_{i}"]) for i in range(count)
    ]
    assert ("gc.auto", "0") in entries
    assert ("gc.pruneExpire", "never") in entries
    assert entries[-4:] == list(backend.git_config())
    with box.staged():
        report = explain(box, argv=False)
    assert "repos=[me/proj] push=false" in report
    assert TOKEN not in report


@asynccontextmanager
async def _client(backend: GitHubBackend | GitHubSSHBackend, rt: Path):
    """Yield a function running git in a directory through the relay."""
    rt.mkdir()
    async with backend.serve(rt):
        server = await relay.serve(backend.socket_path(rt), 0)
        port = server.sockets[0].getsockname()[1]
        env = _env(
            (
                k.replace(str(backend.port), str(port)),
                v.replace(str(backend.port), str(port)),
            )
            for k, v in backend.git_config()
        )

        async def run(cwd: Path, *args: str):
            return await asyncio.to_thread(
                subprocess.run,
                ["git", *args],
                cwd=cwd,
                env=env,
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )

        try:
            yield run
        finally:
            server.close()
            await server.wait_closed()


async def test_real_git_pushes_and_pulls_any_ref(repos, token_file, tmp_path):
    root, bare, work = repos
    seen: list[str | None] = []
    async with _github(root, seen) as upstream:
        backend = GitHubBackend(
            ("me/proj",),
            push=True,
            token_file=token_file,
            upstream_override=lambda _host: upstream,
        )
        async with _client(backend, tmp_path / "rt") as git:
            # Exceed http.postBuffer (1 MiB) so git sends a chunked request.
            head = _commit(work, "big", os.urandom(3 << 20))
            r = await git(work, "push", "origin", "main", "main:refs/tags/v1")
            assert r.returncode == 0, r.stderr
            assert _git(bare, "rev-parse", "main", "v1").split() == [head, head]

            _git(work, "commit", "-q", "--amend", "-m", "rewritten")
            r = await git(work, "push", "--force", "origin", "main", ":refs/tags/v1")
            assert r.returncode == 0, r.stderr
            assert _git(bare, "tag") == ""
            head = _git(work, "rev-parse", "HEAD")

            for i, url in enumerate(
                ("https://github.com/me/proj", "ssh://git@github.com/me/proj.git")
            ):
                r = await git(tmp_path, "clone", "-q", url, f"clone{i}")
                assert r.returncode == 0, r.stderr
                assert _git(tmp_path / f"clone{i}", "rev-parse", "HEAD") == head

            r = await git(work, "ls-remote", "git@github.com:me/other.git")
            assert r.returncode != 0
            assert "GitHub proxy policy refused" in r.stderr
    assert seen
    assert set(seen) == {BASIC}


async def test_fetch_profile_refuses_push_and_works_without_token(repos, tmp_path):
    root, bare, work = repos
    before = _git(bare, "rev-parse", "main")
    seen: list[str | None] = []
    async with _github(root, seen) as upstream:
        backend = GitHubBackend(
            ("me/proj",),
            token_file=tmp_path / "missing",
            upstream_override=lambda _host: upstream,
        )
        async with _client(backend, tmp_path / "rt") as git:
            r = await git(work, "fetch", "origin")
            assert r.returncode == 0, r.stderr
            _commit(work, "new", b"new")
            r = await git(work, "push", "origin", "main")
            assert r.returncode != 0
            assert "403" in r.stderr
    assert _git(bare, "rev-parse", "main") == before
    assert set(seen) == {None}


async def test_rejected_token_is_explained_without_a_prompt(
    repos, token_file, tmp_path
):
    async def unauthorized(_request: web.Request) -> web.Response:
        return web.Response(status=401, headers={"WWW-Authenticate": "Basic"})

    app = web.Application()
    app.router.add_route("*", "/{tail:.*}", unauthorized)
    runner = web.AppRunner(app, access_log=None)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", 0).start()
    upstream = f"http://127.0.0.1:{runner.addresses[0][1]}"
    backend = GitHubBackend(
        ("me/proj",), token_file=token_file, upstream_override=lambda _host: upstream
    )
    try:
        async with _client(backend, tmp_path / "rt") as git:
            r = await git(repos[2], "fetch", "origin")
    finally:
        await runner.cleanup()
    assert r.returncode != 0
    assert "token is missing, invalid, or expired" in r.stderr


@pytest.mark.skipif(shutil.which("bwrap") is None, reason="bubblewrap not installed")
async def test_git_pushes_and_pulls_inside_a_box(repos, token_file):
    root, bare, work = repos
    async with _github(root, []) as upstream:
        backend = GitHubBackend(
            ("me/proj",),
            push=True,
            token_file=token_file,
            upstream_override=lambda _host: upstream,
        )
        async with Box(_spec(work, backend), box_id=str(work)) as box:
            argv = box.command(
                [
                    "/usr/bin/sh",
                    "-ec",
                    (
                        f"cd {work}; git push origin main:refs/heads/boxed;"
                        f" git fetch origin; git rev-parse origin/boxed;"
                        f" test ! -e {token_file}"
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
    assert r.stdout.strip() == _git(bare, "rev-parse", "boxed")


@pytest.fixture
def deploy(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    key = tmp_path / ".ssh/aisan/me/proj.key"
    key.parent.mkdir(parents=True)
    key.write_text("fixture")
    key.chmod(0o600)
    return key


@pytest.mark.parametrize("platform", ["linux", "darwin"])
async def test_deploy_key_profiles(repos, deploy, monkeypatch, platform):
    _, _, work = repos
    monkeypatch.setattr("aisan.session.host_platform", lambda: platform)
    for profile, push in [("github-ssh", False), ("github-ssh-push", True)]:
        (backend,) = EGRESS_PROFILES[profile](work).backends
        assert backend.policy.push is push
        assert backend.supports_shared_net is False
        assert backend.supports_direct_unix_socket is True
        assert deploy in backend.credentials
        assert str(deploy) not in str(backend.git_config())
        await backend.preflight()
        flags = resolve_launcher_flags(
            work,
            base_egress=(),
            unshare_net=True,
            egress_profiles=[profile],
            grants=None,
            binds=None,
        )
        assert [name for name, _ in flags.profiles] == [profile]
        with pytest.raises(LaunchRefused, match="cannot be used with --net"):
            resolve_launcher_flags(
                work,
                base_egress=(),
                unshare_net=False,
                egress_profiles=[profile],
                grants=None,
                binds=None,
            )
    _git(work, "remote", "set-url", "origin", "git@github.com:../proj.git")
    assert not EGRESS_PROFILES["github-ssh"](work)


async def test_deploy_key_preflight(deploy, tmp_path):
    backend = GitHubSSHBackend("Me/Proj.git")
    assert backend.key == deploy
    deploy.chmod(0o644)
    with pytest.raises(PreflightError):
        await backend.preflight()
    deploy.unlink()
    with pytest.raises(PreflightError):
        await backend.preflight()
    target = tmp_path / "outside"
    target.write_text("fixture")
    target.chmod(0o600)
    deploy.symlink_to(target)
    with pytest.raises(PreflightError):
        await backend.preflight()
    deploy.unlink()
    target = target.rename(tmp_path / ".ssh/deploy")
    deploy.symlink_to(target)
    await GitHubSSHBackend("me/proj").preflight()


@pytest.mark.parametrize(
    "request_line",
    [
        b"git-upload-pack /me/other.git\0",
        b"git-upload-pack /me/proj.git/../other\0",
        b"git-upload-pack /me/proj.git\0host=other\0",
        b"git-receive-pack /me/proj.git\0",
        b"git-upload-archive /me/proj.git\0",
        b"git-upload-pack /me/proj.git\0\0extra\0",
        b"git-upload-pack /me/proj.git",
        b"git-upload-pack /me/proj.git;id\0",
    ],
)
def test_ssh_rejects_invalid_service(request_line, deploy):
    assert GitHubSSHBackend("me/proj")._service(request_line) is None


def test_ssh_command_is_fixed(deploy):
    backend = GitHubSSHBackend("ME/Proj.git")
    argv = backend._command("git-upload-pack")
    assert argv[:3] == ["/usr/bin/ssh", "-F", "/dev/null"]
    assert argv[-2:] == ["git@github.com", "git-upload-pack 'me/proj.git'"]
    assert "-oIdentityAgent=none" in argv
    assert "-oStrictHostKeyChecking=yes" in argv
    assert "-oIdentitiesOnly=yes" in argv
    assert f'-oIdentityFile="{deploy}"' in argv


@pytest.mark.parametrize("push", [True, False])
async def test_ssh_real_git(deploy, repos, tmp_path, monkeypatch, push):
    _, bare, work = repos
    backend = GitHubSSHBackend("me/proj", push=push)
    calls = []

    def local_pack(service):
        calls.append(service)
        return [shutil.which(service), str(bare)]

    monkeypatch.setattr(backend, "_command", local_pack)
    async with _client(backend, tmp_path / "rt") as git:
        r = await git(work, "ls-remote", "origin", "HEAD")
        assert r.returncode == 0, r.stderr
        before = _git(bare, "rev-parse", "main")
        assert before in r.stdout
        head = _commit(work, "big", os.urandom(2 << 20))
        r = await git(work, "push", "origin", "main")
        if push:
            assert r.returncode == 0, r.stderr
        else:
            assert r.returncode != 0 and "policy refused" in r.stderr
        expected = head if push else before
        assert _git(bare, "rev-parse", "main") == expected
        r = await git(tmp_path, "clone", "-q", "https://github.com/me/proj", "clone")
        assert r.returncode == 0, r.stderr
        assert _git(tmp_path / "clone", "rev-parse", "HEAD") == expected
        r = await git(work, "ls-remote", "git@github.com:someone/other.git")
        assert r.returncode != 0 and "policy refused" in r.stderr
    assert calls == [
        "git-upload-pack",
        *(["git-receive-pack"] if push else []),
        "git-upload-pack",
    ]
    assert not backend.socket_path(tmp_path / "rt").exists()


async def test_ssh_shutdown_reaps_child(monkeypatch, deploy, tmp_path):
    backend = GitHubSSHBackend("me/proj")
    cat = shutil.which("cat")
    assert cat is not None
    monkeypatch.setattr(backend, "_command", lambda _: [cat])
    async with asyncio.timeout(5):
        async with backend.serve(tmp_path):
            reader, writer = await asyncio.open_unix_connection(
                backend.socket_path(tmp_path)
            )
            packet = b"git-upload-pack /me/proj.git\0"
            writer.write(f"{len(packet) + 4:04x}".encode() + packet + b"next")
            await writer.drain()
            assert await reader.readexactly(4) == b"next"
        assert await reader.read() == b""
        writer.close()
        await writer.wait_closed()


@pytest.mark.parametrize("header", [b"zzzz", b"0000", b"ffff"])
async def test_ssh_invalid_packet_length(deploy, tmp_path, header):
    backend = GitHubSSHBackend("me/proj")
    async with backend.serve(tmp_path):
        reader, writer = await asyncio.open_unix_connection(
            backend.socket_path(tmp_path)
        )
        writer.write(header)
        await writer.drain()
        assert b"ERR GitHub SSH policy refused" in await reader.read()
        writer.close()
        await writer.wait_closed()


@needs_seatbelt
@pytest.mark.parametrize("push", [True, False])
async def test_ssh_inside_darwin_seatbelt_box(deploy, repos, monkeypatch, push):
    _, bare, work = repos
    backend = GitHubSSHBackend("me/proj", push=push)
    calls: list[str] = []

    def local_pack(service: str) -> list[str]:
        calls.append(service)
        exe = shutil.which(service)
        assert exe is not None
        return [exe, str(bare)]

    monkeypatch.setattr(backend, "_command", local_pack)
    spec = depot_tools_job(
        work, egress=(backend,), unshare_net=True, depot_tools=None, platform="darwin"
    )
    box = Box(spec, box_id=f"darwin-gh-ssh-{push}", platform="darwin")

    other_sock = Path(f"/private/tmp/aisan-gh-unauth-{os.getpid()}-{push}.sock")
    other_sock.unlink(missing_ok=True)
    unauth_srv = await asyncio.start_unix_server(
        lambda _r, w: w.close(), str(other_sock)
    )
    try:
        async with box:
            assert box.launch_prefix() == []
            report = explain(box, argv=False)
            assert "direct Unix domain sockets" in report
            assert "github-ssh.sock" in report
            assert "GIT_PROXY_COMMAND=" in report
            assert str(deploy) not in report

            script = (
                "import os, socket, subprocess, sys\n"
                "def git(*args, cwd=None):\n"
                "    return subprocess.run(['git', *args], cwd=cwd, capture_output=True, text=True, timeout=30)\n"
                "r = git('ls-remote', 'origin', 'HEAD')\n"
                "assert r.returncode == 0, r.stderr\n"
                "r_push = git('push', 'origin', 'main:refs/heads/boxed')\n"
                f"if {push!r}:\n"
                "    assert r_push.returncode == 0, r_push.stderr\n"
                "else:\n"
                "    assert r_push.returncode != 0 and 'policy refused' in r_push.stderr, r_push.stderr\n"
                "r_fetch = git('fetch', 'origin')\n"
                "assert r_fetch.returncode == 0, r_fetch.stderr\n"
                "r_clone = git('clone', '-q', 'https://github.com/me/proj', os.path.join(os.environ['TMPDIR'], 'clone'))\n"
                "assert r_clone.returncode == 0, r_clone.stderr\n"
                "r_other = git('ls-remote', 'git@github.com:me/other.git')\n"
                "assert r_other.returncode != 0 and 'policy refused' in r_other.stderr, r_other.stderr\n"
                "r_evil = git('ls-remote', 'git://evil.example/me/proj.git')\n"
                "assert r_evil.returncode != 0 and 'policy refused' in r_evil.stderr, r_evil.stderr\n"
                "try:\n"
                f"    open({str(deploy)!r}).read()\n"
                "    raise SystemExit('KEY_EXPOSED')\n"
                "except PermissionError:\n"
                "    pass\n"
                "u = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)\n"
                "try:\n"
                f"    u.connect({str(other_sock)!r})\n"
                "    raise SystemExit('UNAUTH_SOCK_REACHABLE')\n"
                "except OSError:\n"
                "    pass\n"
                "finally:\n"
                "    u.close()\n"
                "print('DARWIN_GH_SSH_OK')\n"
            )
            r = await asyncio.to_thread(
                subprocess.run,
                box.command([sys.executable, "-c", script]),
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            assert r.returncode == 0, f"OUT={r.stdout!r} ERR={r.stderr!r}"
            assert "DARWIN_GH_SSH_OK" in r.stdout
    finally:
        unauth_srv.close()
        await unauth_srv.wait_closed()
        other_sock.unlink(missing_ok=True)

    head = _git(work, "rev-parse", "HEAD")
    if push:
        assert _git(bare, "rev-parse", "boxed") == head
    else:
        assert "boxed" not in _git(bare, "branch")
    assert calls == [
        "git-upload-pack",
        *(["git-receive-pack"] if push else []),
        "git-upload-pack",
        "git-upload-pack",
    ]
    assert not backend.proxy_wrapper_path(box.runtime_dir).exists()
    assert not backend.socket_path(box.runtime_dir).exists()
    assert not box.runtime_dir.exists()


@needs_seatbelt
async def test_ssh_darwin_box_mixed_with_shared_tcp_backend(
    deploy, repos, tmp_path, monkeypatch
):
    _, bare, work = repos
    state = tmp_path / "state"
    state.mkdir()
    cred = tmp_path / "creds.json"
    cred.write_text(
        json.dumps(
            {
                "claudeAiOauth": {
                    "accessToken": "test-oauth-secret",
                    "expiresAt": 4_102_444_800_000,
                    "subscriptionType": "max",
                }
            }
        )
    )
    cred.chmod(0o600)

    anthropic = AnthropicBackend(credentials=cred)
    ssh_backend = GitHubSSHBackend("me/proj", push=True)
    monkeypatch.setattr(
        ssh_backend,
        "_command",
        lambda svc: [shutil.which(svc) or svc, str(bare)],
    )
    spec = claude_code(
        work, state=state, egress=(anthropic, ssh_backend), unshare_net=True
    )
    box = Box(spec, box_id="darwin-gh-ssh-mixed", platform="darwin")
    async with box:
        assert box.launch_prefix()
        report = explain(box, argv=False)
        assert "authenticated host-loopback TCP + Unix sockets" in report
        assert "github-ssh.sock" in report
        r = await asyncio.to_thread(
            subprocess.run,
            box.command(["/bin/sh", "-ec", "git push origin main:refs/heads/mixed-ok"]),
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        assert r.returncode == 0, f"OUT={r.stdout!r} ERR={r.stderr!r}"
    assert _git(bare, "rev-parse", "mixed-ok") == _git(work, "rev-parse", "HEAD")
    assert not box.runtime_dir.exists()


@needs_seatbelt
async def test_ssh_darwin_box_fetches_packfile_without_pack_pin(
    deploy, repos, tmp_path, monkeypatch
):
    """Git fetch receiving >100 objects invokes index-pack and writes objects/pack."""
    _, bare, work = repos
    other = tmp_path / "other"
    _git(tmp_path, "clone", "-q", str(bare), str(other))
    for i in range(110):
        (other / f"f{i}.bin").write_bytes(os.urandom(128))
    _git(other, "add", ".")
    _git(other, "commit", "-qm", "pack")
    _git(other, "push", "-q", "origin", "main")
    remote_head = _git(bare, "rev-parse", "main")

    backend = GitHubSSHBackend("me/proj", push=True)
    monkeypatch.setattr(
        backend, "_command", lambda svc: [shutil.which(svc) or svc, str(bare)]
    )
    state = tmp_path / "state"
    state.mkdir()
    spec = claude_code(work, state=state, egress=(backend,), unshare_net=True)
    # Fetching egress must not pin objects/pack RO in an isolated box.
    assert not any(
        getattr(b, "path", None) == work / ".git" / "objects" / "pack"
        for b in spec.binds
    )
    box = Box(spec, box_id="darwin-gh-ssh-pack", platform="darwin")
    async with box:
        r = await asyncio.to_thread(
            subprocess.run,
            box.command(
                ["/bin/sh", "-ec", "git fetch origin && git rev-parse origin/main"]
            ),
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        assert r.returncode == 0, f"OUT={r.stdout!r} ERR={r.stderr!r}"
        assert r.stdout.strip() == remote_head


def test_launcher_flags_allows_git_fetch_for_github_profiles(
    repos, deploy, monkeypatch
):
    _, _, work = repos
    monkeypatch.setattr("aisan.session.host_platform", lambda: "darwin")
    flags = resolve_launcher_flags(
        work,
        base_egress=(),
        unshare_net=True,
        egress_profiles=["github-ssh-push"],
        grants=None,
        binds=None,
    )
    assert flags.allows_git_fetch is True
    empty = resolve_launcher_flags(
        work,
        base_egress=(),
        unshare_net=True,
        egress_profiles=None,
        grants=None,
        binds=None,
    )
    assert empty.allows_git_fetch is False
