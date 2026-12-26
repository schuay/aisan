# Copyright 2026 The aisan developers
# SPDX-License-Identifier: MIT

"""Git's native transport, terminated on the host by a fixed SSH command.

Linux boxes reach the host Unix socket through the isolated loopback relay;
macOS Seatbelt boxes dial the per-box Unix socket directly via a host-generated
``GIT_PROXY_COMMAND`` wrapper.

Read exactly one git-daemon request without buffering any negotiation bytes.
SSH then inherits the connected socket for stdin/stdout, not a shell, host agent,
or arbitrary forwarding channel. No client-provided text enters its argv.
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
import shlex
import socket
import stat
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from pathlib import Path

from ..hostproc import neutral_child
from ..proxy.git import RECEIVE_PACK, UPLOAD_PACK
from ..proxy.github import GitHubPolicy
from ..proxy.http import RateLimit
from ..seatbelt import seatbelt_lexpath, seatbelt_path
from ..statedir import write_sealed
from .base import Backend, PreflightError
from .github import PORT, URL_PREFIXES

log = logging.getLogger(__name__)

PROXY_WRAPPER_FILE = "github-ssh-proxy"

# A git:// client sends a pkt-line before the pack protocol. Never pass its
# host or extra parameters to SSH. Git clients accept a v0 server response.
_REQUEST = re.compile(
    rb"(git-upload-pack|git-receive-pack) /([a-zA-Z0-9._/-]+)\0"
    rb"(?:host=127\.0\.0\.1(?::[0-9]+)?\0)?(?:\0version=[012]\0)?"
)


async def _read_exact(conn: socket.socket, size: int) -> bytes:
    loop = asyncio.get_running_loop()
    data = bytearray()
    while len(data) < size:
        chunk = await loop.sock_recv(conn, size - len(data))
        if not chunk:
            raise EOFError
        data.extend(chunk)
    return bytes(data)


async def _request(conn: socket.socket) -> bytes:
    header = await _read_exact(conn, 4)
    if not re.fullmatch(rb"[0-9a-fA-F]{4}", header):
        return b""
    size = int(header, 16)
    if not 4 < size <= 1024:
        return b""
    return await _read_exact(conn, size - 4)


class GitHubSSHBackend(Backend):
    # Mutually exclusive with the token backend: both rewrite the same URLs.
    name = "github-ssh"
    port = PORT
    # git:// has no client auth, so never expose on shared host loopback TCP.
    # macOS Seatbelt isolates access via this box's private Unix domain socket.
    supports_shared_net = False
    supports_direct_unix_socket = True
    allows_git_fetch = True

    def __init__(self, repo: str, *, push: bool = False) -> None:
        self.policy = GitHubPolicy((repo,), push=push)
        (self.repo,) = self.policy.repos
        # Validate again after removing .git, before using either path segment.
        if not re.fullmatch(r"[a-z0-9_-]+/[a-z0-9_-][a-z0-9._-]*", self.repo):
            raise ValueError("invalid GitHub deploy-key repository")
        self.key = Path.home() / ".ssh" / "aisan" / f"{self.repo}.key"
        self.credentials = (self.key, self.key.resolve())

    def proxy_wrapper_path(self, runtime_dir: Path) -> Path:
        return runtime_dir / PROXY_WRAPPER_FILE

    def direct_unix_client_env(self, runtime_dir: Path) -> dict[str, str]:
        """Point macOS Seatbelt Git at this box's Unix-socket proxy wrapper."""
        return {
            "GIT_PROXY_COMMAND": seatbelt_path(self.proxy_wrapper_path(runtime_dir)),
        }

    def prepare(self, runtime_dir: Path) -> None:
        sock = shlex.quote(seatbelt_lexpath(self.socket_path(runtime_dir)))
        wrapper = f"#!/bin/sh\nexec /usr/bin/nc -U {sock}\n"
        write_sealed(self.proxy_wrapper_path(runtime_dir), wrapper, mode=0o700)

    def cleanup_prepared(self, runtime_dir: Path) -> None:
        self.proxy_wrapper_path(runtime_dir).unlink(missing_ok=True)

    def git_config(self) -> tuple[tuple[str, str], ...]:
        return tuple(
            (f"url.git://127.0.0.1:{self.port}/.insteadOf", prefix)
            for prefix in URL_PREFIXES
        )

    def policy_summary(self) -> str:
        return self.policy.describe()

    def _check_key(self) -> None:
        info = self.key.stat()
        resolved = self.key.resolve()
        if resolved != self.credentials[1] or not resolved.is_relative_to(
            (Path.home() / ".ssh").resolve()
        ):
            raise ValueError("deploy key must remain under ~/.ssh")
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_uid != os.getuid()
            or info.st_mode & 0o077
        ):
            raise ValueError("expected a private, user-owned regular file")

    async def preflight(self) -> None:
        try:
            self._check_key()
        except (OSError, ValueError) as exc:
            raise PreflightError(
                self.name, str(exc), f"install a deploy key at {self.key} (mode 0600)"
            ) from exc

    def _service(self, request: bytes) -> str | None:
        match = _REQUEST.fullmatch(request)
        if not match:
            return None
        path = match[2].decode().lower().removesuffix("/")
        if path not in (self.repo, self.repo + ".git"):
            return None
        if match[1] == UPLOAD_PACK.encode():
            return UPLOAD_PACK
        return RECEIVE_PACK if self.policy.push else None

    def _command(self, service: str) -> list[str]:
        # IdentityFile (not -i, which can skip missing files and fall back to
        # default identities). Ignore host aliases, agents and shared sessions.
        return [
            "/usr/bin/ssh",
            "-F",
            "/dev/null",
            "-T",
            "-a",
            "-x",
            "-oBatchMode=yes",
            "-oIdentitiesOnly=yes",
            "-oIdentityAgent=none",
            "-oStrictHostKeyChecking=yes",
            "-oUpdateHostKeys=no",
            "-oClearAllForwardings=yes",
            "-oConnectTimeout=15",
            f'-oIdentityFile="{self.key}"',
            "git@github.com",
            f"{service} '{self.repo}.git'",
        ]

    async def _handle(self, conn: socket.socket) -> None:
        with conn, suppress(ConnectionError, EOFError, TimeoutError):
            async with asyncio.timeout(10):
                service = self._service(await _request(conn))
                if not service:
                    error = b"ERR GitHub SSH policy refused repository or operation\n"
                    await asyncio.get_running_loop().sock_sendall(
                        conn, f"{len(error) + 4:04x}".encode() + error
                    )
                    return
            conn.setblocking(True)
            with neutral_child({}) as child:
                proc = await asyncio.create_subprocess_exec(
                    *self._command(service),
                    stdin=conn,
                    stdout=conn,
                    cwd=child.cwd,
                    env=child.env,
                    start_new_session=True,
                )
                conn.close()
                try:
                    async with asyncio.timeout(3600):
                        await proc.wait()
                finally:
                    if proc.returncode is None:
                        with suppress(ProcessLookupError):
                            proc.kill()
                        await proc.wait()

    @asynccontextmanager
    async def serve(
        self, runtime_dir: Path, *, platform: str | None = None
    ) -> AsyncIterator[None]:
        del platform
        await self.preflight()
        path = self.socket_path(runtime_dir)
        loop = asyncio.get_running_loop()
        rate = RateLimit(per_minute=60)
        active: set[asyncio.Task[None]] = set()

        def done(task: asyncio.Task[None]) -> None:
            active.discard(task)
            if not task.cancelled() and (exc := task.exception()):
                log.error("GitHub SSH connection failed: %s", exc)

        async def accept(listener: socket.socket) -> None:
            while True:
                conn, _ = await loop.sock_accept(listener)
                if len(active) >= 8 or not rate.allow():
                    conn.close()
                    continue
                task = asyncio.create_task(self._handle(conn))
                active.add(task)
                task.add_done_callback(done)

        path.unlink(missing_ok=True)
        with socket.socket(socket.AF_UNIX) as listener:
            listener.bind(str(path))
            try:
                listener.setblocking(False)
                listener.listen(8)
                server = asyncio.create_task(accept(listener))
                try:
                    yield
                finally:
                    server.cancel()
                    for task in active:
                        task.cancel()
                    await asyncio.gather(server, *active, return_exceptions=True)
            finally:
                path.unlink(missing_ok=True)
