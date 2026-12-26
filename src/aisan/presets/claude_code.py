# Copyright 2026 The aisan developers
# SPDX-License-Identifier: MIT

"""Confine Claude Code with isolated state and host-side credentials.

The profile mounts a writable worktree and state directory plus an optional
read-only settings file. It doesn't mount ``~/.claude/.credentials.json``.
Claude Code sends a per-box placeholder to the local relay, which replaces it
with the host OAuth token or API key.

``CLAUDE_CONFIG_DIR`` points to writable session state and user instructions.
User skills are read-only inside it, because Claude Code resolves them under
that variable rather than ``~/.claude``. Operator settings remain read-only
through ``--settings``. Standard installs need no extra runtime bind because
Claude Code and Node live beneath the read-only ``/usr`` mount; other
installations must supply ``extra_ro`` paths.

Interactive use with bubblewrap's ``--new-session`` remains untested. The
measurements for this profile used headless ``-p`` turns.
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
    EnsurePath,
    PinnedSymlink,
    host_platform,
)
from ..spec import DEFANG_ENV, NESTING_ENV, BoxSpec, Limits

# Return promptly when the relay is unavailable. Testing reached no answer after
# 180 seconds with retries and returned code 1 in one second with retries disabled.
_RETRY_ENV = (("CLAUDE_CODE_MAX_RETRIES", "0"),)

# Disable the updater because the isolated network can't reach npm.
_UPDATER_ENV = (("DISABLE_AUTOUPDATER", "1"),)

# Disable direct feature-flag, telemetry, and error-reporting connections to
# api.anthropic.com. ANTHROPIC_BASE_URL doesn't redirect them. A strace run saw
# ten direct connection attempts, including four successful connections with
# shared networking.
#
# Both variables are required. The first disables traffic; the second retains
# disk-cached feature flags instead of using compiled defaults. Debug logs with
# a disabled flag showed:
#
#   both set   -- "off, from GrowthBook (the disk cache of an earlier session)"
#   first only -- "off, from the default (GrowthBook is off for this session)"
_FLAGS_ENV = (
    ("CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC", "1"),
    ("CLAUDE_CODE_GB_DISK_CACHE_WHEN_TELEMETRY_OFF", "1"),
)


def claude_code_binary() -> Path | None:
    """Return the host ``claude`` entry point, if installed."""
    found = shutil.which("claude")
    return Path(found) if found else None


def claude_code_argv(
    prompt: str, *, settings: Path | None = None, extra: tuple[str, ...] = ()
) -> list[str]:
    """Build a headless command with an optional read-only settings file."""
    argv = ["claude"]
    if settings is not None:
        argv += ["--settings", str(settings)]
    return [*argv, *extra, "-p", prompt]


def claude_code(
    worktree: Path,
    *,
    state: Path,
    egress: tuple[Backend, ...] = (),
    config: Path | None = None,
    skills: Path | None = None,
    extra_ro: tuple[Path, ...] = (),
    extra_env: tuple[tuple[str, str], ...] = (),
    unshare_net: bool = True,
    pin_packs: bool | None = None,
    allow_git_worktrees: bool = False,
    cgroup_slice: str = "",
    tmp_size_mb: int = 2048,
    home_size_mb: int = 1024,
    memory_max: str = "32G",
    cpu_quota: str = "",
    tasks_max: int = 4096,
    platform: str | None = None,
) -> BoxSpec:
    """Build a Claude Code confinement spec for ``worktree``."""
    home = Path.home()
    is_darwin = (host_platform() if platform is None else platform) == "darwin"
    skills_bind: list[BindSpec] = []
    if skills is not None:
        skills_bind = [
            PinnedSymlink(skills.resolve(), state / "skills")
            if is_darwin
            else BindOver(skills, state / "skills")
        ]
    effective_pin_packs = (
        (unshare_net and not any(b.allows_git_fetch for b in egress))
        if pin_packs is None
        else pin_packs
    )
    if allow_git_worktrees:
        effective_pin_packs = False
    binds: list[BindSpec] = [
        *(Bind(p, RO, optional=True, guard=False) for p in extra_ro),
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
        # Operator settings stay read-only below the writable home tmpfs, and
        # nothing may be mounted below them.
        *([Bind(config, RO)] if config is not None else []),
        # The writable root already exposes an embedded state directory and
        # allows Claude Code to create it after assembly.
        *([] if state.is_relative_to(worktree) else [Bind(state, RW)]),
        # Claude Code 2.1.259 resolves user skills as `$CLAUDE_CONFIG_DIR/skills`,
        # so host skills reach the box only inside the state directory. They stay
        # read-only there, below the writable state bind.
        *skills_bind,
    ]
    return BoxSpec(
        root=worktree,
        binds=tuple(binds),
        # Private tmpfs mounts provide writable home and /tmp scratch space.
        tmpfs=(("/tmp", tmp_size_mb << 20), (str(home), home_size_mb << 20)),  # noqa: S108
        env=(
            *DEFANG_ENV.items(),
            *NESTING_ENV.items(),
            *GC_ENV,
            ("HOME", str(home)),
            ("PATH", DARWIN_DEFAULT_PATH if is_darwin else "/usr/bin"),
            # Claude Code stores sessions and reads user instructions here.
            ("CLAUDE_CONFIG_DIR", str(state)),
            *_RETRY_ENV,
            *_UPDATER_ENV,
            *_FLAGS_ENV,
            *extra_env,
        ),
        egress=egress,
        unshare_net=unshare_net,
        ensure=(
            *git_host_files(
                worktree,
                pin_packs=effective_pin_packs,
                allow_worktrees=allow_git_worktrees,
            ),
            # bwrap would otherwise create this mount point on the host through
            # the writable state bind. On Darwin `Box._stage` creates a symlink.
            *(
                [EnsurePath(state / "skills", is_dir=True)]
                if skills and not is_darwin
                else []
            ),
        ),
        limits=Limits(
            memory_max=memory_max,
            cpu_quota=cpu_quota,
            tasks_max=tasks_max,
            slice_unit=cgroup_slice,
        ),
    )


def claude_code_default(
    worktree: Path,
    *,
    pin_packs: bool | None = None,
    allow_git_worktrees: bool = False,
) -> BoxSpec:
    """Build the deployment-independent profile used by ``explain``."""
    return claude_code(
        worktree,
        state=worktree / ".aisan-claude-state",
        pin_packs=pin_packs,
        allow_git_worktrees=allow_git_worktrees,
    )
