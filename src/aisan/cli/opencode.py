# Copyright 2026 The aisan developers
# SPDX-License-Identifier: MIT

"""Launch an interactive OpenCode session inside a repository box.

The worktree is writable, while Git steering files remain read-only and sibling
worktrees remain hidden. The payload runs in a thread so the host proxy event
loop can serve model requests. Terminal settings survive the cleared
environment.

Sessions use OpenCode v2.0.29 standalone mode so the service inherits
the box configuration. ``--auto`` approves tools within the box boundary.

Usage:
    aisan opencode [repo] [flags] -- [opencode args...]

Flags override AISAN_OPENCODE_PROVIDER and AISAN_OPENCODE_MODEL. Otherwise use
the host config model, then its most recent model. AISAN_OPENCODE_UPSTREAM
overrides the provider API base.
"""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

from aisan.egress.openai_compat import DEFAULT_CATALOG, OpenAICompatBackend
from aisan.opencode_config import config_file, read_config, select_model
from aisan.opencode_provider import resolve_provider
from aisan.presets.opencode import opencode, opencode_binary
from aisan.sandbox import RO, Bind, BindOver, BindSpec, PinnedSymlink, host_platform
from aisan.session import (
    LaunchRefused,
    git_config_binds,
    git_config_env,
    interactive_parser,
    mcp_launcher_binds,
    parse_interactive_args,
    resolve_launcher_flags,
    run_interactive,
    state_dir,
    terminal_env,
    upstream_transport,
)
from aisan.session_mcp import mcp_search_path, opencode_host_mcp
from aisan.statedir import ensure_sealed_dir

# Honor the host's XDG config location for global OpenCode instructions.
USER_MEMORY = (
    Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    / "opencode"
    / "AGENTS.md"
)


def user_memory_bind(source: Path, *, state: Path | None = None) -> list[BindSpec]:
    """Bind host instructions at the config path read inside the box.

    The host source honors ``XDG_CONFIG_HOME``. On Darwin, OpenCode receives a
    per-box ``XDG_CONFIG_HOME`` inside ``state`` so ``AGENTS.md`` is staged as a
    ``PinnedSymlink``; on Linux ``BindOver`` is used only when the source
    differs from the default destination.
    """
    if not source.exists():
        return []
    if host_platform() == "darwin" and state is not None:
        return [
            PinnedSymlink(
                source.resolve(), state / "xdg-config" / "opencode" / "AGENTS.md"
            )
        ]
    dst = Path.home() / ".config" / "opencode" / "AGENTS.md"
    if source.resolve() == dst.resolve():
        return [Bind(dst, RO)]
    if host_platform() == "darwin":
        return [Bind(source.resolve(), RO)]
    return [BindOver(source, dst)]


def parse_args(argv: list[str]):
    parser = interactive_parser("aisan opencode", "opencode")
    parser.add_argument(
        "--provider",
        default=os.environ.get("AISAN_OPENCODE_PROVIDER"),
        help="provider id in host config or the opencode catalog"
        " (default: $AISAN_OPENCODE_PROVIDER or host preference)",
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("AISAN_OPENCODE_MODEL"),
        help="bare model key, selected through inline config"
        " (default: $AISAN_OPENCODE_MODEL or host preference)",
    )
    parser.add_argument(
        "--upstream",
        default=os.environ.get("AISAN_OPENCODE_UPSTREAM"),
        help="full API base URL; overrides host config and catalog"
        " (default: $AISAN_OPENCODE_UPSTREAM, host baseURL, then catalog)",
    )
    parser.add_argument(
        "--no-upstream-auth",
        action="store_true",
        help="send no upstream Authorization header; never read auth.json",
    )
    return parse_interactive_args(parser, argv)


async def _main(argv: list[str]) -> int:
    args, payload = parse_args(argv)
    repo = Path(args.repo).resolve()

    # Keep session history outside the worktree.
    state = state_dir("opencode", repo)
    mcp_config = state / "aisan-host-mcp.json"

    source = config_file()
    try:
        document = read_config(source, strict=True)
        args.provider, args.model = select_model(document, args.provider, args.model)
        selected = resolve_provider(
            args.provider,
            args.model,
            source=source,
            document=document,
            catalog=DEFAULT_CATALOG,
            upstream=args.upstream,
        )
    except (OSError, ValueError, TypeError) as error:
        print(error, file=sys.stderr)
        return 2
    auth_mode = "none" if args.no_upstream_auth else "api-key"
    backend = OpenAICompatBackend(
        provider=args.provider,
        model=args.model,
        resolved=selected,
        upstream_auth=auth_mode,
        transport=upstream_transport(),
    )
    print(
        selected.description(auth_mode), file=sys.stdout if args.explain else sys.stderr
    )
    try:
        flags = resolve_launcher_flags(
            repo,
            base_egress=(backend,),
            unshare_net=not args.net,
            egress_profiles=args.egress,
            grants=args.grant,
            binds=args.binds,
        )
    except LaunchRefused as e:
        print(e, file=sys.stderr)
        return e.code
    # The bind specs decide which host declarations this box may start.
    mcp = opencode_host_mcp(source, allow=flags.mcp, document=document)
    spec = opencode(
        repo,
        state=state,
        egress=(backend,),
        extra_ro=mcp_launcher_binds(mcp),
        extra_env=(
            # Include mounted home launchers when MCP is enabled.
            ("PATH", mcp_search_path(local_bin=mcp.enabled)),
            *((("OPENCODE_CONFIG", str(mcp_config)),) if mcp.enabled else ()),
            *terminal_env(),
        ),
        unshare_net=not args.net,
        pin_packs=not args.net and not flags.allows_git_fetch,
        allow_git_worktrees=flags.allows_git_worktrees,
    )
    # Bind the XDG-aware Git config file without its credential directory.
    spec = spec.with_binds(git_config_binds()).with_env(git_config_env())
    # A user bind file cannot make this writable: the stricter read-only mode
    # wins at the default path, and a bind-over conflicts with a user entry.
    spec = spec.with_binds(user_memory_bind(USER_MEMORY, state=state))

    def prepare() -> None:
        if host_platform() == "darwin":
            import shutil

            # Keep XDG config/cache/state directories sealed and reset ephemeral
            # config and catalog cache between Darwin runs to match Linux's home
            # tmpfs behavior.
            shutil.rmtree(state / "xdg-config", ignore_errors=True)
            shutil.rmtree(state / "xdg-cache", ignore_errors=True)
            ensure_sealed_dir(state / "xdg-config")
            ensure_sealed_dir(state / "xdg-config" / "opencode")
            ensure_sealed_dir(state / "xdg-cache")
            ensure_sealed_dir(state / "xdg-cache" / "opencode")
            ensure_sealed_dir(state / "xdg-state")
        if mcp.enabled:
            mcp.write(mcp_config)

    return await run_interactive(
        client="opencode",
        harness="opencode",
        executable="opencode",
        repo=repo,
        state=state,
        spec=spec,
        # The outer sandbox provides the tool permission boundary.
        command=lambda _box: [
            "opencode",
            "--auto",
            "--standalone",
            *payload,
        ],
        binary=opencode_binary,
        flags=flags,
        explain_only=args.explain,
        prepare=prepare,
        mcp=mcp,
    )


def main(argv: list[str] | None = None) -> int:
    return asyncio.run(_main(sys.argv[1:] if argv is None else argv))


if __name__ == "__main__":
    raise SystemExit(main())
