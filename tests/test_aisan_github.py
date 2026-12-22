# Copyright 2026 The aisan developers
# SPDX-License-Identifier: MIT

from __future__ import annotations

import asyncio
import base64
import dataclasses
import os
import shutil
import subprocess
from contextlib import asynccontextmanager
from pathlib import Path

import pytest
from aiohttp import web

from aisan import Box
from aisan.egress import known_credential_paths
from aisan.egress.base import PreflightError
from aisan.egress.github import GitHubBackend, default_credentials, repo_from_url
from aisan.explain import explain
from aisan.gitbinds import append_git_config, origin_url
from aisan.presets import EGRESS_PROFILES, depot_tools_job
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


def _spec(root: Path, backend: GitHubBackend):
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
async def _client(backend: GitHubBackend, rt: Path):
    """Yield a function running git in a directory through the relay."""
    rt.mkdir()
    async with backend.serve(rt):
        server = await relay.serve(backend.socket_path(rt), 0)
        port = server.sockets[0].getsockname()[1]
        env = _env(
            (k, v.replace(str(backend.port), str(port)))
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
