# Copyright 2026 The aisan developers
# SPDX-License-Identifier: MIT

"""Bind a self-contained Python tool root together with its interpreter.

A venv is not self-contained: ``bin/python`` links to an installation outside
it, whose stdlib CPython locates from the link chain. Binding the venv alone
starts the interpreter but fails its first import. Every caller that mounts a
tool root uses `interpreter_binds` so the two are never bound apart.
"""

from __future__ import annotations

from pathlib import Path

from .launch import interpreter_roots
from .sandbox import host_platform
from .seatbelt import darwin_surface_covers


# These shared trees contain state for many tools, including credentials such as
# OpenCode's auth.json. Refuse launchers that would require mounting one whole.
def shared_roots(home: Path) -> frozenset[Path]:
    return frozenset(
        {
            home,
            home / ".local",
            home / ".local" / "share",
            home / ".local" / "state",
            home / ".config",
            home / ".cache",
            home / "Library",
            home / "Library" / "Application Support",
            home / "Library" / "Caches",
            home / "Library" / "Preferences",
        }
    )


def is_tool_root(root: Path) -> bool:
    """Return whether `root` is a venv, proven by its layout.

    Path depth alone cannot prove a root: the grandparent of a console script in
    ``~/.local/bin`` is ``~/.local``. Require ``pyvenv.cfg`` or the
    ``bin/python`` a uv tool root carries, and refuse the shared trees.
    """
    home = Path.home().resolve()
    return root not in shared_roots(home) and (
        (root / "pyvenv.cfg").is_file() or (root / "bin" / "python").exists()
    )


def interpreter_binds(python: Path) -> list[Path]:
    """Return the read-only roots the interpreter at `python` needs.

    Each root its symlink chain traverses is inferred from path depth by
    `interpreter_roots`. A shared tree on the chain is a link farm, not a
    prefix, and is omitted. A chain that ends in one has no prefix to bind, so
    the interpreter's stdlib would be unreadable; that raises `ValueError`.

    On Darwin, omit roots the fixed system surface already exposes, such as a
    Homebrew interpreter. Its prefix is a symlink, which Seatbelt refuses as a
    destination.
    """
    if not python.is_symlink():
        return []
    shared = shared_roots(Path.home().resolve())
    roots = interpreter_roots(python)
    if roots and roots[-1] in shared:
        raise ValueError(
            f"{python} resolves to an interpreter in {roots[-1]}, which is not"
            " an installation prefix; point the venv at an installed Python"
        )
    darwin = host_platform() == "darwin"
    return [
        p
        for p in roots
        if p not in shared and not (darwin and darwin_surface_covers(p))
    ]
