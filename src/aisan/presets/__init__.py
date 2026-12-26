# Copyright 2026 The aisan developers
# SPDX-License-Identifier: MIT

"""Pure functions that build adjustable ``BoxSpec`` values.

Presets select binds, environment, and limits without starting services,
reading configuration, using the network, or retaining state. Registry entries
remain deployment-independent so ``explain --dry-run`` can inspect them on a
fresh host.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from ..egress.base import EgressProfile
from ..spec import BoxSpec, Grant
from .antigravity import antigravity, antigravity_default
from .claude_code import claude_code, claude_code_default
from .codex import codex, codex_default
from .depot_tools_job import (
    depot_tools_grant,
    depot_tools_job,
    depot_tools_job_default,
    gerrit,
    v8_rbe,
    v8_rbe_shared_net,
)
from .git_worktrees import git_worktrees_grant
from .github import github, github_push, github_ssh, github_ssh_push
from .opencode import opencode, opencode_default
from .samply import samply_grant
from .security_server import security_server_grant

PRESETS: dict[str, Callable[[Path], BoxSpec]] = {
    "antigravity": antigravity_default,
    "claude_code": claude_code_default,
    "codex": codex_default,
    "opencode": opencode_default,
    "depot_tools_job": depot_tools_job_default,
}

# Egress profiles resolve project-specific backends and mounts from the box root.
EGRESS_PROFILES: dict[str, Callable[[Path], EgressProfile]] = {
    "gerrit": gerrit,
    "github": github,
    "github-push": github_push,
    "github-ssh": github_ssh,
    "github-ssh-push": github_ssh_push,
    "v8-rbe": v8_rbe,
    # This profile exposes the LUCI credential to a shared-network box.
    "v8-rbe-with-net-unsafe": v8_rbe_shared_net,
}

# Grants describe host tools and caches and don't depend on the box root.
GRANTS: dict[str, Callable[[], Grant]] = {
    "depot_tools": depot_tools_grant,
    # This grant unseals .git/worktrees and unpins .git/config for coordinators.
    "git-worktrees": git_worktrees_grant,
    # This grant lets Darwin boxes holding it exchange Mach ports.
    "samply": samply_grant,
    # This grant lets a shared-network Darwin box talk to `securityd`.
    "security-server": security_server_grant,
}

__all__ = [
    "EGRESS_PROFILES",
    "GRANTS",
    "PRESETS",
    "antigravity",
    "antigravity_default",
    "claude_code",
    "claude_code_default",
    "codex",
    "codex_default",
    "depot_tools_grant",
    "depot_tools_job",
    "depot_tools_job_default",
    "gerrit",
    "git_worktrees_grant",
    "github",
    "github_push",
    "github_ssh",
    "github_ssh_push",
    "opencode",
    "opencode_default",
    "samply_grant",
    "security_server_grant",
    "v8_rbe",
    "v8_rbe_shared_net",
]
