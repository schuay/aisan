# Copyright 2026 The aisan developers
# SPDX-License-Identifier: MIT

"""Grant multi-worktree and local Git config writes inside a coordinator box.

Normal boxes seal ``.git/worktrees`` and pin ``.git/config`` read-only so a
compromised box cannot alter sibling worktrees or steer later host-side Git
commands. Coordinator workflows that create and remove worktrees (``git
worktree add/remove``), run verifiers in sibling worktrees, or persist
clone-local Git state (``git config --local``, branch tracking) opt in with
``--grant git-worktrees``.

``.git/hooks``, ``.git/objects/info/alternates``, ``.git/config.worktree``, and
submodule steering files remain pinned read-only.
"""

from __future__ import annotations

from ..spec import Grant


def git_worktrees_grant() -> Grant:
    """Allow managing ``.git/worktrees`` and writing ``.git/config``."""
    return Grant(
        allow_git_worktrees=True,
        notice=(
            "WARNING: .git/worktrees and .git/config are writable in this box"
            " (do not run untrusted host git commands in this clone without"
            " reviewing .git/config and worktrees)."
        ),
    )
