# Copyright 2026 The aisan developers
# SPDX-License-Identifier: MIT

"""Confine Codex with isolated per-repository state.

``CODEX_HOME`` points at a per-repository writable state directory, never the
host's ``~/.codex``. Sessions and local preferences persist there, while the
Responses backend supplies highest-precedence CLI config for the provider route
and disabled non-model egress. The user config remains writable for repository
trust and TUI preferences.

Host skills mount at ``~/.agents/skills``, one of the roots Codex scans. The
other user-level root, ``$CODEX_HOME/skills``, is where Codex materializes its
own bundled skills under ``.system``, so it must stay writable.

The box doesn't mount the host credential. Codex sends a placeholder bearer to
the local backend, which replaces it with the host credential.

``codex_argv`` tells Codex that bubblewrap already confines the client and every
command it launches. This avoids a nested command sandbox.
"""

from __future__ import annotations

import shutil
from pathlib import Path

from ..egress.base import Backend
from ..gitbinds import GC_ENV, git_binds, git_host_files
from ..sandbox import (
    DARWIN_DEFAULT_PATH,
    RO,
    RW,
    Bind,
    BindOver,
    BindSpec,
    PinnedSymlink,
    host_platform,
)
from ..spec import DEFANG_ENV, NESTING_ENV, BoxSpec, Limits

_CODEX_APP_CLI = Path("/Applications/ChatGPT.app/Contents/Resources/codex-cli")


def _darwin_skills_binds(skills: Path, state: Path, home: Path) -> list[BindSpec]:
    """Expose host skills on Darwin without overwriting `$CODEX_HOME/skills/.system`."""
    agents_root = home / ".agents" / "skills"
    if (
        skills.resolve() == agents_root.resolve()
        and not agents_root.is_symlink()
        and not any(p.is_symlink() for p in agents_root.parents)
    ):
        return [Bind(agents_root, RO)]
    if not skills.is_dir():
        return [Bind(skills, RO)]
    entries: list[BindSpec] = []
    for child in sorted(skills.iterdir()):
        if child.name == ".system" or not child.exists():
            continue
        entries.append(PinnedSymlink(child.resolve(), state / "skills" / child.name))
    return entries


def codex_binary() -> Path | None:
    """Return the host ``codex`` entry point, if installed."""
    found = shutil.which("codex")
    return Path(found) if found else None


def codex_argv(
    extra: tuple[str, ...] = (), *, overrides: tuple[str, ...] = ()
) -> list[str]:
    """Build arguments for Codex running in the outer sandbox."""
    config = [arg for value in overrides for arg in ("--config", value)]
    daemon = ["--no-daemon"] if host_platform() == "darwin" else []
    return [
        "codex",
        "--dangerously-bypass-approvals-and-sandbox",
        *daemon,
        *config,
        *extra,
    ]


def codex(
    worktree: Path,
    *,
    state: Path,
    egress: tuple[Backend, ...] = (),
    skills: Path | None = None,
    extra_ro: tuple[Path, ...] = (),
    extra_env: tuple[tuple[str, str], ...] = (),
    unshare_net: bool = True,
    pin_packs: bool | None = None,
    allow_git_worktrees: bool = False,
    cgroup_slice: str = "",
    tmp_size_mb: int = 2048,
    home_size_mb: int = 1024,
    memory_max: str = "8G",
    cpu_quota: str = "",
    tasks_max: int = 4096,
    platform: str | None = None,
) -> BoxSpec:
    """Build a Codex confinement spec for ``worktree``."""
    home = Path.home()
    is_darwin = (host_platform() if platform is None else platform) == "darwin"
    app_cli_binds: list[BindSpec] = []
    darwin_path = DARWIN_DEFAULT_PATH
    if is_darwin and (_CODEX_APP_CLI / "bin" / "codex").is_file():
        app_cli_binds = [Bind(_CODEX_APP_CLI, RO, guard=False)]
        darwin_path = f"{_CODEX_APP_CLI / 'bin'}:{DARWIN_DEFAULT_PATH}"
    skills_binds: list[BindSpec] = []
    if skills:
        skills_binds = (
            _darwin_skills_binds(skills, state, home)
            if is_darwin
            else [BindOver(skills, home / ".agents" / "skills")]
        )
    effective_pin_packs = (
        (unshare_net and not any(b.allows_git_fetch for b in egress))
        if pin_packs is None
        else pin_packs
    )
    if allow_git_worktrees:
        effective_pin_packs = False
    binds: list[BindSpec] = [
        *(Bind(p, RO, optional=True, guard=False) for p in extra_ro),
        *app_cli_binds,
        # Keep shared Git objects writable, pin steering files read-only, and
        # hide sibling worktrees. Plain checkouts receive the same steering pins.
        #
        # Hiding sibling refs makes their unique objects appear unreachable.
        # Pin packs read-only in an isolated network without git fetch egress to
        # prevent Git GC pruning those objects from the shared store.
        *git_binds(
            worktree,
            pin_packs=effective_pin_packs,
            allow_worktrees=allow_git_worktrees,
        ),
        *([] if state.is_relative_to(worktree) else [Bind(state, RW)]),
        # Codex 0.153.4 scans `$CODEX_HOME/skills`, `~/.agents/skills`, and two
        # worktree roots. Use the home root on Linux; on Darwin link individual
        # entries into `$CODEX_HOME/skills` while leaving `.system` writable.
        *skills_binds,
    ]
    return BoxSpec(
        root=worktree,
        binds=tuple(binds),
        tmpfs=(("/tmp", tmp_size_mb << 20), (str(home), home_size_mb << 20)),  # noqa: S108
        env=(
            *DEFANG_ENV.items(),
            *NESTING_ENV.items(),
            *GC_ENV,
            ("HOME", str(home)),
            ("PATH", darwin_path if is_darwin else "/usr/bin"),
            ("CODEX_HOME", str(state)),
            *extra_env,
        ),
        egress=egress,
        unshare_net=unshare_net,
        ensure=git_host_files(
            worktree,
            pin_packs=effective_pin_packs,
            allow_worktrees=allow_git_worktrees,
        ),
        limits=Limits(
            memory_max=memory_max,
            cpu_quota=cpu_quota,
            tasks_max=tasks_max,
            slice_unit=cgroup_slice,
        ),
        mach_profiles=("codex-cfprefs",) if is_darwin else (),
    )


def codex_default(
    worktree: Path,
    *,
    pin_packs: bool | None = None,
    allow_git_worktrees: bool = False,
) -> BoxSpec:
    """The deployment-free registry shape used by ``explain``."""
    return codex(
        worktree,
        state=worktree / ".aisan-codex-state",
        pin_packs=pin_packs,
        allow_git_worktrees=allow_git_worktrees,
    )
