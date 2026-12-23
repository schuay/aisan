# Copyright 2026 The aisan developers
# SPDX-License-Identifier: MIT

"""Egress profiles for git access to the launched repository's GitHub origin."""

from __future__ import annotations

from pathlib import Path

from ..egress.base import EgressProfile
from ..gitbinds import origin_url


def _profile(root: Path, *, push: bool, ssh: bool = False) -> EgressProfile:
    from ..egress.github import GitHubBackend, repo_from_url

    url = origin_url(root)
    repo = repo_from_url(url) if url else None
    if repo is None:
        return EgressProfile()
    if ssh:
        from ..egress.github_ssh import GitHubSSHBackend

        try:
            backend = GitHubSSHBackend(repo, push=push)
        except ValueError:
            return EgressProfile()
        return EgressProfile(backends=(backend,))
    return EgressProfile(backends=(GitHubBackend((repo,), push=push),))


def github(root: Path) -> EgressProfile:
    """Allow fetches from the GitHub repository that ``origin`` names."""
    return _profile(root, push=False)


def github_push(root: Path) -> EgressProfile:
    """Allow fetches from and pushes to any ref of the ``origin`` repository."""
    return _profile(root, push=True)


def github_ssh(root: Path) -> EgressProfile:
    """Fetch from origin with a host-only GitHub deploy key."""
    return _profile(root, push=False, ssh=True)


def github_ssh_push(root: Path) -> EgressProfile:
    """Also push to origin with its write-enabled deploy key."""
    return _profile(root, push=True, ssh=True)
