# Copyright 2026 The aisan developers
# SPDX-License-Identifier: MIT

"""Load user-written bind specs from a TOML format.

The format adds mounts without requiring users to copy and modify a launcher.
Callers add the result to a preset. Every mount from a spec file is plain, and
overlaps resolve as `sandbox` describes: the deeper path wins below it, the
stricter mode wins at one path, and a plain mount at or below a guard the
preset owns is refused::

    # a user spec, in full
    ro = [                       # optional: absent on this host -> dropped
        "~/ro_repo",             # reference material comes and goes
    ]
    rw = [                       # mandatory: missing -> the launch refuses
        "~/rw_repo",
        "~/ro_repo/scratch",     # a writable hole inside a read-only mount
    ]
    ro_optional = [              # the same as `ro`, with the optionality spelled
        "~/.config/other-app",   # out next to an `rw_optional` list
    ]
    rw_optional = [              # writable, but absent on this host -> dropped
        "~/.config/some-app",    # one spec shared by hosts with different apps
    ]
    overlay = [                  # mandatory: warm to read, writable, discarded
        "~/.cache/some-tool-store",
    ]
    path = [                     # prepended to the box PATH
        "~/tooling",             # must be covered by a mount named above
    ]
    mcp = [                      # host MCP servers this box may start
        "v8-mcp",                # the launcher binary by name ...
        "~/tools/nvim-mcp/bin/nv",  # ... or by full path
    ]
    include = [                  # other spec files, merged with this one
        "./base-userbinds.toml",
    ]

    [proxy.mytool]               # host-side HTTP reverse proxy with route allowlist
    config_file     = "~/.config/mytool/config.toml"
    upstream_key    = "servers.prod.url"
    token_key       = "servers.prod.token"
    url_env         = "MYTOOL_SERVER"
    placeholder_env = "MYTOOL_TOKEN"
    allow           = ["GET /api/items", "GET /api/items/*", "POST /api/items"]

`~` expands to the user's home. Relative paths resolve from the spec file's
directory, allowing checked-in specs to refer to neighboring repositories.
Included files use the same resolution.

Nesting across keys is how a file states a mixed tree: `rw` above `ro` pins a
subtree, `ro` above `rw` opens a hole. Neither the order of keys nor the order
of files carries meaning. Two files that name one path with different modes
get the stricter one; that is not an error because it is what a stricter
include is for.

An explicit include list keeps the composed set visible in the file instead of
the operator's command line. Diamond includes apply a shared file once. Direct
or transitive include cycles are rejected with the full chain.

The repository's measured use cases determine optionality. A missing read-only
reference is skipped, while a missing writable path is an error because the box
would lack a requested output location. Overlays are also mandatory because an
absent shared tool cache can cause an offline rebuild to hang.

`rw_optional` is the opt-out for writable paths, for a spec shared by hosts
that do not all have the same applications. Dropping a writable bind never
widens the box: writable is the least strict mode, so whatever shows through
at that path is as strict or stricter, and guard and credential checks run on
the written entry whether or not its source exists. The cost is persistence,
not confinement. Where the path lies below a tmpfs such as the box home, the
box can still create it, and those writes vanish at exit; a path created on
the host after launch is not picked up. A path one file lists under `rw` and
another under `rw_optional` is mandatory. Overlays have no optional form;
that case uses the Python API.

`ro_optional` is a second spelling of `ro`, which is already optional. It
exists so a shared spec can say so beside its `rw_optional` list. One file
may not name a path under both.

`mcp` names the host-declared MCP servers the box may start. Without it the
box starts none. A host client config is one shared list that grows as tools
are added for interactive work, and an unattended box should not gain a
channel because of an entry written for an attended one.

An entry matches a declaration by its config name, by the basename of its
command, or by the command's full path. `~` expands; a relative path is
rejected because the spec file's directory is not where a command resolves.
A command admits every declaration that runs it, so a multiplexer such as
`npx` admits each server it launches; name those by config name.
The single entry `*` admits every local stdio declaration, which is the
behavior from before this key existed. Entries union across the include tree,
so a `*` anywhere in it admits everything.

A full path selects, it does not mount. The launcher binds still come from
`session_mcp`, under its tool-root and credential rules, and a spec can only
narrow what the host already declares. A name here therefore carries no
capability that an unfiltered import would not have given.

An entry that is a venv, such as a `uv tool` root, also mounts the interpreter
installation its `bin/python` links to, read-only, unless another entry
already covers it. Without it the interpreter starts but cannot import its
stdlib.

`path` accepts only directories. Every entry must be covered by a mount from the
merged include tree, so it adds no filesystem
access. It only makes an already mounted tool discoverable without symlinks that
could break argv0-relative bootstrap logic.

The format excludes arbitrary environment values, removals, reordering, globs,
`Seal`, and `BindOver`. Those operations require reviewed Python policy or may
carry capabilities that a mount-only file cannot reveal. Includes name files
explicitly so readers can see the complete set and its order.

`load` accepts the egress tuple so it can reject user mounts that overlap a
backend credential. It rejects the written source even if a later mount would
hide the credential. `Box._sandbox` separately evaluates the finished mount
order, covering both user files and hand-built specs.

The guard also rejects credentials owned by other known backends. For example,
a Claude box must keep `~/.codex` out even when Codex isn't in its egress tuple.
The same rule covers `~/.ssh` and `~/.gnupg`.

This loader does not add Git-specific binds. Interactive sessions treat the
entire root as belonging to the session. Hand-built specs that need a linked
worktree's external Git metadata can add `git_binds`, as demonstrated by
`aisan-claude-specs.py`.
"""

from __future__ import annotations

import os
import sys
import tomllib
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

from .egress import known_credential_paths
from .egress.base import Backend, credential_exposure, credential_overlap
from .egress.reverse import ProxySpec
from .proxy.http import MAX_BODY_BYTES
from .proxy.reverse import DEFAULT_ALLOW_HEADERS, DEFAULT_RPM
from .sandbox import RO, RW, Bind, BindSpec, Overlay
from .toolroot import interpreter_binds, is_tool_root

__all__ = ["UserSpec", "load"]

# Always refuse the host's SSH and GnuPG private-key stores, plus the macOS
# Keychain directory on Darwin. None belongs in an agent box; host-side Git or a
# purpose-specific deploy key handles pushes. This is intentionally narrower
# than a general list of sensitive directories.
_REFUSED_KEY_STORES = (".ssh", ".gnupg")
_DARWIN_KEY_STORES = ("Library/Keychains",)


def _refused_key_stores() -> tuple[Path, ...]:
    """Return key-store paths using the current home directory."""
    names = (
        (*_REFUSED_KEY_STORES, *_DARWIN_KEY_STORES)
        if sys.platform == "darwin"
        else _REFUSED_KEY_STORES
    )
    return tuple(Path.home() / name for name in names)


# Keys that produce mounts. `path` adds no mount and must be covered by one of
# these entries.
_MOUNT_KEYS = ("overlay", "ro", "ro_optional", "rw", "rw_optional")

# Complete set of accepted keys. `include` names other spec files, `mcp` names
# host MCP servers, and `proxy` declares host-side HTTP reverse proxies.
_KEYS = (*_MOUNT_KEYS, "path", "include", "mcp", "proxy")

_PROXY_KEYS = frozenset(
    {
        "allow",
        "allow_headers",
        "auth_header",
        "auth_scheme",
        "config_file",
        "max_body_bytes",
        "optional",
        "placeholder_env",
        "rpm",
        "token_env",
        "token_file",
        "token_key",
        "upstream",
        "upstream_env",
        "upstream_key",
        "url_env",
    }
)

# Admits every local stdio declaration. The format has no other glob.
WILDCARD = "*"


@dataclass(frozen=True)
class UserSpec:
    """The mounts, covered PATH entries, MCP selectors, and proxies of one include tree.

    Callers apply the mount fields through `with_binds` and `with_path_prefix`
    after parsing the file once. `mcp` goes to `session_mcp`, which matches it
    against the host declarations. `proxies` are instantiated into
    `ReverseProxyBackend` instances by the launcher.
    """

    binds: list[BindSpec]
    path: tuple[Path, ...]
    mcp: tuple[str, ...] = ()
    proxies: tuple[ProxySpec, ...] = ()


def load(path: Path, *, egress: tuple[Backend, ...]) -> UserSpec:
    """Load and validate mounts and PATH entries from a user spec.

    Malformed input raises `ValueError` naming the file and key. A missing file
    propagates `FileNotFoundError` because the caller supplied the wrong path.

    `egress` is mandatory because omitting it would disable credential checks.
    Callers without backends pass an explicit empty tuple.
    """
    spec = _with_interpreters(path, _load(path, egress, [], set()), egress)
    _assert_path_coverage(path, spec)
    return spec


def _with_interpreters(
    path: Path, spec: UserSpec, egress: tuple[Backend, ...]
) -> UserSpec:
    """Add the interpreter roots of every mounted tool root, read-only.

    Run on the merged include tree: a root another entry already covers keeps
    that entry's mode instead of being pinned read-only below it.
    """
    mounted = [b.path for b in spec.binds if hasattr(b, "path")]
    extra: list[Path] = []
    for root in mounted:
        if not is_tool_root(root):
            continue
        try:
            roots = interpreter_binds(root / "bin" / "python")
        except ValueError as e:
            raise ValueError(f"{path}: {e}") from e
        extra += [
            r
            for r in roots
            if r not in extra and not any(r.is_relative_to(m) for m in mounted)
        ]
    if not extra:
        return spec
    binds = [*spec.binds, *(Bind(r, RO, optional=True, guard=False) for r in extra)]
    _refuse_credentials(path, binds, egress, spec.proxies)
    return UserSpec(binds, spec.path, spec.mcp, spec.proxies)


def _assert_path_coverage(path: Path, spec: UserSpec) -> None:
    """Require every PATH directory to lie below an emitted mount.

    Check the merged include tree so a shared include can cover entries from
    either branch. Normalize paths before containment checks to prevent `..`
    components from appearing covered while escaping the mount. User binds mount
    each source at the same path inside the box.
    """
    mounted = [Path(os.path.normpath(b.path)) for b in spec.binds if hasattr(b, "path")]
    for d in spec.path:
        if not any(Path(os.path.normpath(d)).is_relative_to(m) for m in mounted):
            raise ValueError(
                f"{path}: path entry {d} is not covered by any ro, rw or overlay"
                " entry in the spec or its includes -- a PATH directory the box"
                " does not mount resolves nothing"
            )


def _load(
    path: Path,
    egress: tuple[Backend, ...],
    chain: list[Path],
    expanded: set[Path],
) -> UserSpec:
    """Load one file while tracking include ancestry and prior expansions.

    `chain` supports cycle detection and diagnostics. `expanded` ensures a
    diamond include applies its shared file once.
    """
    here = path.resolve()
    if here in chain:
        raise ValueError(
            f"{path}: include cycle: " + " -> ".join(str(p) for p in (*chain, here))
        )
    expanded.add(here)
    try:
        with path.open("rb") as f:
            doc = tomllib.load(f)
    except tomllib.TOMLDecodeError as e:
        raise ValueError(f"{path} is not valid TOML: {e}") from e

    unknown = sorted(set(doc) - set(_KEYS))
    if unknown:
        raise ValueError(
            f"{path}: unknown key(s) {', '.join(map(repr, unknown))};"
            f" expected any of {', '.join(map(repr, _KEYS))}"
        )

    inner_binds: list[BindSpec] = []
    inner_dirs: list[Path] = []
    inner_mcp: list[str] = []
    inner_proxies: list[ProxySpec] = []
    for spec_file in _entries(path, doc.get("include", []), "include"):
        # A file expanded through another branch is a duplicate. A file in the
        # active chain must reach `_load` so the cycle is reported.
        target = spec_file.resolve()
        if target in expanded and target not in (*chain, here):
            continue
        if not spec_file.is_file():
            # Name both sides of a missing include relationship.
            raise ValueError(f"{path}: include {spec_file} is not a file")
        inner = _load(spec_file, egress, [*chain, here], expanded)
        inner_binds += inner.binds
        inner_dirs += inner.path
        inner_mcp += inner.mcp
        inner_proxies += inner.proxies

    # Omitted keys represent empty lists.
    mounts = {key: _entries(path, doc.get(key, []), key) for key in _MOUNT_KEYS}
    for (a, first), (b, second) in combinations(mounts.items(), 2):
        both = [str(p) for p in first if p in second]
        if both:
            # One path cannot have two modes within the same file.
            raise ValueError(
                f"{path}: {both[0]} appears in both {a} and {b} -- pick one"
            )

    # Spec mounts are plain: another spec entry may sit below any of them.
    binds: list[BindSpec] = [*inner_binds]
    binds += [Overlay(p, guard=False) for p in _dedup(mounts["overlay"])]
    binds += [
        Bind(p, RO, optional=True, guard=False)
        for p in _dedup([*mounts["ro"], *mounts["ro_optional"]])
    ]
    binds += [Bind(p, RW, guard=False) for p in _dedup(mounts["rw"])]
    binds += [
        Bind(p, RW, optional=True, guard=False) for p in _dedup(mounts["rw_optional"])
    ]

    dirs = _dedup([*inner_dirs, *_entries(path, doc.get("path", []), "path")])
    # Includes first, like mounts, so one spec can add to what it includes.
    servers = tuple(
        dict.fromkeys([*inner_mcp, *_mcp_entries(path, doc.get("mcp", []))])
    )
    proxies = _merge_proxies(
        path, inner_proxies, _proxy_entries(path, doc.get("proxy", {}))
    )
    # Check PATH coverage once after merging. Per-file checks would make diamond
    # includes depend on which branch expanded the shared file first.

    _refuse_credentials(path, binds, egress, proxies)
    return UserSpec(binds, tuple(dirs), servers, proxies)


def _refuse_credentials(
    path: Path,
    binds: list[BindSpec],
    egress: tuple[Backend, ...],
    proxies: tuple[ProxySpec, ...] = (),
) -> None:
    """Reject binds that expose a backend credential or a private key store."""
    exposure = credential_exposure(tuple(binds), egress)
    if exposure is not None:
        src, backend, cred = exposure
        raise ValueError(
            f"{path}: {src} would expose the {backend.name} backend's"
            f" credential at {cred} -- a user bind may not name it, nor"
            " anything containing it or inside it"
        )
    # Also protect credentials belonging to backends absent from this box.
    sources = [
        src
        for spec in binds
        if (src := getattr(spec, "path", None) or getattr(spec, "src", None))
        is not None
    ]
    for proxy in proxies:
        hit = credential_overlap(sources, proxy.credentials)
        if hit is not None:
            src, cred = hit
            raise ValueError(
                f"{path}: {src} would expose the {proxy.name} proxy's"
                f" credential at {cred} -- a user bind may not name it, nor"
                " anything containing it or inside it"
            )
    keys = credential_overlap(sources, _refused_key_stores())
    if keys is not None:
        src, store = keys
        raise ValueError(
            f"{path}: {src} would expose the private key store at {store} --"
            " a user bind may not name it, nor anything containing it or"
            " inside it"
        )
    other = credential_overlap(sources, known_credential_paths())
    if other is not None:
        src, cred = other
        raise ValueError(
            f"{path}: {src} would expose the credential at {cred} -- it belongs"
            " to a backend this box does not carry, but a box that can read it"
            " can use it"
        )


def _entries(path: Path, raw: object, key: str) -> list[Path]:
    """Return `raw` as expanded absolute paths, or raise a named `ValueError`.

    Expand paths before overlap and duplicate checks so equivalent spellings
    compare equally. Preserve symlink spelling because it determines the mount
    destination; credential checks resolve aliases separately.
    """
    if not isinstance(raw, list) or not all(
        isinstance(e, str) and e.strip() for e in raw
    ):
        raise ValueError(f"{path}: {key} must be an array of non-empty path strings")
    out = []
    for entry in raw:
        # A path separator would become a second unchecked PATH entry when joined.
        if os.pathsep in entry:
            raise ValueError(f"{path}: {key} entry {entry!r} contains {os.pathsep!r}")
        try:
            p = Path(entry).expanduser()
        except RuntimeError as e:
            # Convert failed user expansion into the loader's named error form.
            raise ValueError(
                f"{path}: {key} entry {entry!r} cannot be expanded: {e}"
            ) from e
        if not p.is_absolute():
            p = path.parent / p
        out.append(p)
    return out


def _mcp_entries(path: Path, raw: object) -> list[str]:
    """Return validated MCP selectors, or raise a named `ValueError`.

    Entries stay as written because `session_mcp` resolves them against the
    host declarations and the box PATH. Only the spelling is checked here: a
    relative path would otherwise look like it resolves from the spec file's
    directory, which is not where a command is found.
    """
    if not isinstance(raw, list) or not all(
        isinstance(e, str) and e.strip() for e in raw
    ):
        raise ValueError(f"{path}: mcp must be an array of non-empty strings")
    for entry in raw:
        if entry == WILDCARD:
            continue
        if WILDCARD in entry:
            raise ValueError(
                f"{path}: mcp entry {entry!r} contains {WILDCARD!r}; the only"
                f" glob is the single entry {WILDCARD!r}, which admits every"
                " local stdio server the host declares"
            )
        if os.pathsep in entry:
            raise ValueError(f"{path}: mcp entry {entry!r} contains {os.pathsep!r}")
        if "/" in entry and not Path(entry).expanduser().is_absolute():
            raise ValueError(
                f"{path}: mcp entry {entry!r} is a relative path -- name the"
                " server, its command, or the command's absolute path"
            )
    return list(raw)


def _expand_path(path: Path, entry: object, key: str) -> Path:
    if not isinstance(entry, str) or not entry.strip():
        raise ValueError(f"{path}: {key} must be a non-empty path string")
    if os.pathsep in entry:
        raise ValueError(f"{path}: {key} entry {entry!r} contains {os.pathsep!r}")
    try:
        p = Path(entry).expanduser()
    except RuntimeError as e:
        raise ValueError(
            f"{path}: {key} entry {entry!r} cannot be expanded: {e}"
        ) from e
    if not p.is_absolute():
        p = path.parent / p
    return p


def _proxy_entries(path: Path, raw: object) -> list[ProxySpec]:
    """Parse ``[proxy.<name>]`` tables into validated ``ProxySpec`` values."""
    if not isinstance(raw, dict) or any(
        not isinstance(name, str) or not isinstance(entry, dict)
        for name, entry in raw.items()
    ):
        raise ValueError(f"{path}: proxy must be a table of [proxy.<name>] tables")
    out: list[ProxySpec] = []
    for name, entry in raw.items():
        where = f"{path}: [proxy.{name}]"
        unknown = sorted(set(entry) - _PROXY_KEYS)
        if unknown:
            raise ValueError(
                f"{where}: unknown key(s) {', '.join(map(repr, unknown))};"
                f" expected any of {', '.join(map(repr, sorted(_PROXY_KEYS)))}"
            )
        if "url_env" not in entry:
            raise ValueError(f"{where}: missing required key 'url_env'")
        if "allow" not in entry:
            raise ValueError(f"{where}: missing required key 'allow'")
        raw_allow = entry["allow"]
        if not isinstance(raw_allow, list) or not all(
            isinstance(item, str) for item in raw_allow
        ):
            raise ValueError(f"{where}: allow must be an array of route rule strings")
        raw_headers = entry.get("allow_headers")
        if raw_headers is None:
            allow_headers = DEFAULT_ALLOW_HEADERS
        elif isinstance(raw_headers, list) and all(
            isinstance(item, str) for item in raw_headers
        ):
            allow_headers = tuple(raw_headers)
        else:
            raise ValueError(
                f"{where}: allow_headers must be an array of header name strings"
            )
        config_file = (
            _expand_path(path, entry["config_file"], f"proxy.{name}.config_file")
            if "config_file" in entry
            else None
        )
        token_file = (
            _expand_path(path, entry["token_file"], f"proxy.{name}.token_file")
            if "token_file" in entry
            else None
        )
        try:
            spec = ProxySpec(
                name=name,
                url_env=entry["url_env"],
                allow=tuple(raw_allow),
                upstream=entry.get("upstream"),
                upstream_env=entry.get("upstream_env"),
                upstream_key=entry.get("upstream_key"),
                token_env=entry.get("token_env"),
                token_file=token_file,
                token_key=entry.get("token_key"),
                config_file=config_file,
                placeholder_env=entry.get("placeholder_env"),
                auth_header=entry.get("auth_header", "Authorization"),
                auth_scheme=entry.get("auth_scheme", "Bearer"),
                allow_headers=allow_headers,
                rpm=entry.get("rpm", DEFAULT_RPM),
                max_body_bytes=entry.get("max_body_bytes", MAX_BODY_BYTES),
                optional=entry.get("optional", False),
            )
        except (TypeError, ValueError) as e:
            raise ValueError(f"{path}: {e}") from e
        out.append(spec)
    return out


def _merge_proxies(
    path: Path, inner: list[ProxySpec], own: list[ProxySpec]
) -> tuple[ProxySpec, ...]:
    merged: list[ProxySpec] = []
    seen: set[str] = set()
    for proxy in (*inner, *own):
        if proxy.name in seen:
            raise ValueError(f"{path}: duplicate proxy definition {proxy.name!r}")
        seen.add(proxy.name)
        merged.append(proxy)
    return tuple(merged)


def _dedup(paths: list[Path]) -> list[Path]:
    """Return unique paths in first-occurrence order."""
    seen: set[Path] = set()
    return [p for p in paths if not (p in seen or seen.add(p))]
