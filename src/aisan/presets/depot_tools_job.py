# Copyright 2026 The aisan developers
# SPDX-License-Identifier: MIT

"""Build confinement profiles for depot_tools workspaces.

The profile mounts the workspace read-write, external dependency targets
read-only, the Git metadata needed in the workspace, depot_tools, and a private
copy-on-write vpython cache. It also disables depot_tools operations that need
network access.

The V8-specific helpers configure remote builds. Host-side model and RBE
backends attach credentials to requests, while the box receives only local
endpoints. Without RBE, builds use Siso's offline fallback.

The default private network has no external route or access to host loopback.
Relays listen on Unix sockets mounted from the runtime directory.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

from ..egress.base import Backend, EgressProfile
from ..gitbinds import GC_ENV, external_symlink_targets, git_binds, git_host_files
from ..sandbox import (
    DARWIN_DEFAULT_BINS,
    RO,
    RW,
    Bind,
    BindSpec,
    EnsurePath,
    Overlay,
    WriteRegex,
    host_platform,
)
from ..seatbelt import darwin_selected_xcode_app, seatbelt_path
from ..spec import DEFANG_ENV, NESTING_ENV, BoxSpec, Grant, Limits

_XCODE_DEV_DIR = Path("/Applications/Xcode.app/Contents/Developer")
_VPYTHON_WRITE_SUFFIXES = (
    r"/store/\.[^/]+\.lock",
    r"/store/[^/]+/stamp",
)

# The wrappers otherwise update the read-only depot_tools checkout on every run.
# DEPOT_TOOLS_UPDATE disables the update, CIPD sync, and Python bootstrap. Its
# file-based alternative cannot be added beneath the read-only bind (measured
# with bubblewrap 0.12.0).
#
# `git cl presubmit` fetches the live CL description and validates OWNERS
# through authenticated Gerrit endpoints. PRESUBMIT_SKIP_NETWORK skips those
# checks because the box has no SSO cookie, while keeping local lint, formatting,
# and copyright checks.
#
# An in-box presubmit therefore doesn't validate OWNERS or the CL description.
# CQ runs the complete checks.
_DEPOT_TOOLS_ENV = (
    ("DEPOT_TOOLS_UPDATE", "0"),
    ("PRESUBMIT_SKIP_NETWORK", "1"),
)

# `git cl upload` saves the CL description to this file in the depot_tools root
# before every push and aborts when it cannot. Nothing executes it, so the box
# may write it.
_DESCRIPTION_BACKUP = ".git_cl_description_backup"


def _vpython_cache(*, is_darwin: bool | None = None) -> Path:
    """Return the host vpython cache path used by depot_tools."""
    darwin = (host_platform() == "darwin") if is_darwin is None else is_darwin
    if darwin:
        return Path.home() / "Library" / "Caches" / f"vpython-root.{os.getuid()}"
    return Path.home() / ".cache" / f"vpython-root.{os.getuid()}"


def _tool_cache_overlays(*, is_darwin: bool | None = None) -> list[Path]:
    """Return host tool caches that need confined write access."""
    cache = _vpython_cache(is_darwin=is_darwin)
    return [cache] if cache.is_dir() else []


def _tool_cache_binds(*, is_darwin: bool) -> list[BindSpec]:
    caches = _tool_cache_overlays(is_darwin=is_darwin)
    if is_darwin:
        return [WriteRegex(p, _VPYTHON_WRITE_SUFFIXES) for p in caches]
    return [Overlay(p) for p in caches]


def depot_tools_root() -> Path | None:
    """Find the depot_tools checkout through ``autoninja`` on ``PATH``."""
    autoninja = shutil.which("autoninja")
    return Path(autoninja).parent if autoninja else None


def _active_xcode_dev_dir() -> Path | None:
    """Return `Contents/Developer` for the active Xcode bundle on Darwin."""
    if _XCODE_DEV_DIR.is_dir():
        return _XCODE_DEV_DIR
    selected = darwin_selected_xcode_app()
    if selected is not None:
        dev = selected / "Contents" / "Developer"
        if dev.is_dir():
            return Path(seatbelt_path(dev))
    return None


def _active_macos_sdk(xcode_dev: Path) -> Path | None:
    """Return `MacOSX.sdk` for `xcode_dev` (or CommandLineTools) on Darwin."""
    for candidate in (
        xcode_dev
        / "Platforms"
        / "MacOSX.platform"
        / "Developer"
        / "SDKs"
        / "MacOSX.sdk",
        Path("/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk"),
    ):
        if candidate.is_dir():
            return Path(seatbelt_path(candidate))
    return None


def depot_tools_grant(
    depot_tools: Path | None = None, *, platform: str | None = None
) -> Grant:
    """Grant access to depot_tools and its copy-on-write caches.

    The tree is read-only except for the ``git cl`` description backup. The
    grant also adds depot_tools to ``PATH`` and disables operations that need
    network access. ``depot_tools`` overrides PATH-based discovery. Return an
    empty grant when no checkout is available.
    """
    root = depot_tools if depot_tools is not None else depot_tools_root()
    if root is None:
        # The environment settings apply only when the tool tree is mounted.
        return Grant()
    is_darwin = (host_platform() if platform is None else platform) == "darwin"
    grant_env = list(_DEPOT_TOOLS_ENV)
    if is_darwin:
        grant_env.append(("DEPOT_TOOLS_BUILD_TELEMETRY", "0"))
        xcode_dev = _active_xcode_dev_dir()
        if xcode_dev is not None:
            grant_env.append(("DEVELOPER_DIR", str(xcode_dev)))
            sdk = _active_macos_sdk(xcode_dev)
            if sdk is not None:
                grant_env.append(("SDKROOT", str(sdk)))
    backup = root / _DESCRIPTION_BACKUP
    return Grant(
        binds=(
            *_tool_cache_binds(is_darwin=is_darwin),
            Bind(root, RO, optional=True),
            Bind(backup, RW),
        ),
        path=(root,),
        env=tuple(grant_env),
        ensure=(EnsurePath(backup, is_dir=False),),
    )


def sisoenv_path(worktree: Path) -> Path:
    """Return the V8 checkout's ``.sisoenv`` path."""
    return (worktree / "build" / "config" / "siso" / ".sisoenv").resolve()


# The shared instance used by V8 checkouts in this deployment.
RBE_PROJECT = "rbe-chromium-untrusted"


def sisoenv_paths(root: Path) -> list[Path]:
    """Find distinct ``.sisoenv`` files in ``root`` and its direct children."""
    children = sorted(p for p in root.iterdir() if p.is_dir()) if root.is_dir() else []
    found = {p for p in map(sisoenv_path, (root, *children)) if p.exists()}
    return sorted(found)


def v8_rbe(root: Path) -> EgressProfile:
    """Configure host-proxied V8 remote builds for an isolated network.

    Return an empty profile when no ``.sisoenv`` exists. Import the backend here
    to keep proxy dependencies out of preset imports.
    """
    from ..egress.reapi import ReapiBackend

    paths = sisoenv_paths(root)
    if not paths:
        return EgressProfile()
    return EgressProfile(backends=(ReapiBackend(project=RBE_PROJECT, sisoenv=paths),))


def gerrit(_root: Path) -> EgressProfile:
    """Configure host-proxied Gerrit access for an isolated Linux box.

    Uses the host ``git-credential-luci`` login, allows reads, private drafts,
    ``git fetch``, and ``Commit-Queue`` 0/1 votes, and disallows publishing and
    git push.
    """
    from ..egress.gerrit import GerritBackend

    return EgressProfile(backends=(GerritBackend(identity="host-login"),))


def v8_rbe_shared_net(_root: Path) -> EgressProfile:
    """Configure V8 remote builds for a box sharing the host network.

    A plaintext proxy on host loopback would be available to every local
    process. This profile instead mounts the LUCI credential store read-only and
    lets Siso authenticate directly. The resulting cloud token represents the
    user's full account, including chromium-review, for the session lifetime.

    Siso does not read the LUCI store unless told to, and the box's cleared
    environment drops the operator's own setting, so the profile names the
    helper that reads the mounted store.
    """
    from ..egress.reapi import LUCI_STORE

    if not LUCI_STORE.is_dir():
        return EgressProfile()
    return EgressProfile(
        binds=(Bind(LUCI_STORE, RO),),
        env=(("SISO_CREDENTIAL_HELPER", "luci-auth"),),
        notice=(
            f"WARNING: {LUCI_STORE} is mounted in the box"
            " (full LUCI account access, including chromium-review)."
        ),
    )


def depot_tools_job(
    worktree: Path,
    *,
    egress: tuple[Backend, ...] = (),
    extra_ro: tuple[Path, ...] = (),
    extra_path: tuple[str, ...] = (),
    depot_tools: Path | None = None,
    unshare_net: bool = True,
    pin_packs: bool | None = None,
    allow_git_worktrees: bool = False,
    cgroup_slice: str = "",
    tmp_size_mb: int = 4096,
    home_size_mb: int = 1024,
    memory_max: str = "32G",
    cpu_quota: str = "",
    tasks_max: int = 4096,
    platform: str | None = None,
) -> BoxSpec:
    """Build a confinement spec rooted at ``worktree``.

    Dependency targets and ``extra_ro`` paths are optional. Git pins and the
    read-write worktree are required because they enforce the confinement
    boundary. Validate the worktree here because ``BoxSpec`` doesn't access the
    filesystem.
    """
    if not worktree.is_dir():
        raise ValueError(
            f"box root does not exist: {worktree}"
            " (a box is rooted at a real directory: bound rw, and its cwd)"
        )
    target_platform = host_platform() if platform is None else platform
    grant = depot_tools_grant(depot_tools, platform=target_platform)
    home = Path.home()
    is_darwin = target_platform == "darwin"
    sys_bins = DARWIN_DEFAULT_BINS if is_darwin else ("/usr/bin",)
    # Keep depot_tools first and include launcher directories for bare MCP commands.
    path_env = ":".join([*(str(d) for d in grant.path), *extra_path, *sys_bins])
    effective_pin_packs = (
        (unshare_net and not any(b.allows_git_fetch for b in egress))
        if pin_packs is None
        else pin_packs
    )
    if allow_git_worktrees:
        effective_pin_packs = False
    # Box adds the runtime, interpreter, and backend mounts. Git pins are
    # guards below the writable worktree and its metadata. Caller paths are
    # plain so the caller's other mounts may refine them.
    binds: list[BindSpec] = [
        *grant.binds,
        *(Bind(p, RO, optional=True) for p in external_symlink_targets(worktree)),
        *(Bind(p, RO, optional=True, guard=False) for p in extra_ro),
        *git_binds(
            worktree,
            pin_packs=effective_pin_packs,
            allow_worktrees=allow_git_worktrees,
        ),
    ]
    return BoxSpec(
        root=worktree,
        binds=tuple(binds),
        # A size-capped tmpfs hides the real home while allowing tool caches.
        # The box also receives a private, size-capped /tmp.
        tmpfs=(("/tmp", tmp_size_mb << 20), (str(home), home_size_mb << 20)),  # noqa: S108
        env=(
            # Sandbox clears the environment before applying these values.
            *DEFANG_ENV.items(),
            *NESTING_ENV.items(),
            ("HOME", str(home)),
            ("PATH", path_env),
            *GC_ENV,
            *grant.env,
        ),
        egress=egress,
        unshare_net=unshare_net,
        ensure=(
            *git_host_files(
                worktree,
                pin_packs=effective_pin_packs,
                allow_worktrees=allow_git_worktrees,
            ),
            *grant.ensure,
        ),
        limits=Limits(
            memory_max=memory_max,
            cpu_quota=cpu_quota,
            tasks_max=tasks_max,
            slice_unit=cgroup_slice,
        ),
    )


def depot_tools_job_default(
    worktree: Path,
    *,
    pin_packs: bool | None = None,
    allow_git_worktrees: bool = False,
) -> BoxSpec:
    """Build the deployment-independent profile used by ``explain --dry-run``."""
    return depot_tools_job(
        worktree,
        pin_packs=pin_packs,
        allow_git_worktrees=allow_git_worktrees,
    )
