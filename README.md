# aisan

Run coding agents inside a sandbox (`bubblewrap` on Linux, `sandbox-exec` on
macOS) with no network and no credentials. Model calls go through a host-side
proxy that checks requests and attaches credentials.

```sh
uv tool install aisan   # or: python -m pip install aisan
aisan claude /path/to/repo
```

Supported launchers: `aisan claude`, `aisan codex`, `aisan agy`, `aisan opencode`.
Flags before `--` go to `aisan`; everything after `--` is passed to the agent.

- **No credentials in the box.** Auth files and host keychains stay outside the
  sandbox. The agent gets a placeholder token; the host proxy swaps in the real
  credential.
- **No network by default.** Linux boxes use an isolated network namespace with
  a Unix-socket relay to the proxy; macOS boxes block network access except the
  proxy port. Pass `--net` to allow host networking (credentials still stay out
  of the box).
- **Minimal filesystem.** Only the repo (`rw`), system libraries (`ro`), and an
  isolated `$HOME` and `/tmp` are visible unless you add binds. Host stdio MCP
  servers are disabled unless explicitly allowed in a `--binds` file.

<p align="center">
  <img src="https://raw.githubusercontent.com/schuay/aisan/main/docs/demo.gif" width="660"
       alt="Reading credentials, listing ~/.ssh, and fetching https://example.com succeed on the host and fail inside an aisan box.">
</p>

## Inspecting a sandbox

Pass `--explain` to any launcher to print the resolved mounts, proxies,
environment, and sandbox command without starting the agent:

```sh
aisan claude /path/to/repo --explain
```

<p align="center">
  <img src="https://raw.githubusercontent.com/schuay/aisan/main/docs/explain.svg" width="660"
       alt="aisan claude --explain output">
</p>

## Extending a box

### Bind specs (`--binds FILE`)

Pass one or more TOML files with `--binds` to add paths, MCP servers, or HTTP
reverse proxies:

```toml
include     = ["common.toml"]
ro          = ["~/depot_tools"]
rw_optional = ["~/.cache/mytool"]
overlay     = ["~/.cache/vpython-root.1000"]  # Linux only
path        = ["~/depot_tools"]
mcp         = ["v8-mcp"]                      # or ["*"] for all local stdio servers
```

- `ro` / `ro_optional` and `rw_optional` are skipped if missing; missing `rw` or
  `overlay` paths refuse launch.
- `path` entries are prepended to `PATH` and must lie inside a mounted directory.
- `[proxy.<name>]` defines a host-side reverse proxy for a REST tool, exposing
  only an allowlist of routes while keeping its token/config outside the box.
- Bind specs cannot mount known credential files or key stores (`~/.ssh`,
  `~/.gnupg`, keychains, backend/proxy credentials).

See [examples/depot_tools.toml](examples/depot_tools.toml),
[examples/mcp.toml](examples/mcp.toml), and
[examples/proxy.toml](examples/proxy.toml).

### Grants and egress profiles

- `--grant NAME`: built-in bundles of mounts, `PATH`, and env vars:
  - `depot_tools` — mounts `depot_tools` and disables network updates/telemetry
  - `git-worktrees` — unseals `.git/worktrees` and allows writing `.git/config` for coordinator workflows (keeps hooks and alternates pinned read-only)
  - `security-server` (macOS, requires `--net`) — allows `com.apple.SecurityServer` for legacy TLS trust lookups
  - `samply` (macOS) — allows `samply record` IPC channels
- `--egress NAME`: optional host-side proxies for tools in the repo:
  - `v8-rbe` — plaintext HTTP/2 REAPI proxy for Siso
  - `gerrit` (Linux) — restricted Gerrit/git-fetch proxy using host LUCI auth
  - `github` (Linux): `git fetch` from the repo's GitHub `origin`
  - `github-push` (Linux): also `git push` to any branch or tag of `origin`
  - `github-ssh` / `github-ssh-push`: same operations with a host deploy key instead of a token
  - `v8-rbe-with-net-unsafe` — mounts `~/.config/chrome_infra` directly for `--net` sessions

The `github` and `github-push` profiles work with existing SSH or HTTPS remotes. They read a token
from `~/.config/aisan/github-token` (mode 0600) on the host. Use a fine-grained
token limited to the repositories you need, with only Contents access. Fetching a
public repo needs no token. With `github-push`, an agent can publish anything it
can read in the box and can force-push or delete refs, subject to the repo's
branch protection.

### GitHub deploy keys

For `owner/repo`, install a dedicated, non-interactive deploy key at
`~/.ssh/aisan/owner/repo.key` (lowercase, without `.git`, mode 0600). A symlink
within `~/.ssh` works. Verify GitHub's host key in `~/.ssh/known_hosts` first.

```sh
mkdir -p -m 700 ~/.ssh/aisan/owner
ln -s ~/.ssh/repo_deploy ~/.ssh/aisan/owner/repo.key
aisan claude --egress github-ssh /path/to/repo
# Inside the box:
git ls-remote origin HEAD
```

Choose **one** GitHub profile. Git rewrites SSH and HTTPS URLs to the isolated
host proxy (loopback relay on Linux, direct Unix socket on macOS). Only the
launch-time origin's Git pack services are available;
no SSH agent, host SSH configuration, token, shell, LFS, or forwarding. The host
runs SSH with strict host-key checking. Use a read-only key where possible.
`github-ssh-push` also permits publishing anything the box can read and deleting
or force-updating refs, subject to the deploy key's permissions and repo rules.

### Inspecting upstream traffic

Route host-proxy model traffic through an intercepting proxy (e.g. Burp Suite):

```sh
AISAN_UPSTREAM_PROXY=http://127.0.0.1:8080 \
AISAN_UPSTREAM_CA=~/burp-ca.der \
aisan claude /path/to/repo
```

## Requirements

- Python 3.12+ on Linux or macOS
- **Linux:** `bubblewrap` (`bwrap`) with unprivileged user namespaces; optional `systemd-run --user` for cgroup limits
- **macOS:** built-in `/usr/bin/sandbox-exec`
- The host agent CLI (`claude`, `codex`, `agy`, or `opencode`) installed and logged in
- Optional: `pip install 'aisan[google-auth]'` for Vertex ADC credential minting on Linux

## Plugins

Out-of-tree subcommands can register under the `aisan.commands` entry-point group:

```toml
[project.entry-points."aisan.commands"]
mycmd = "my_pkg.cli:main"
```

```sh
uv tool install aisan --with git+ssh://example.com/my-pkg
aisan mycmd /path/to/repo
```

## Development

```sh
uv sync
git config core.hooksPath .githooks
uv run pytest
```

## Security, status, license

- Security model and reporting: [SECURITY.md](SECURITY.md)
- Status: pre-1.0, API is unstable
- License: MIT ([LICENSE](LICENSE))
