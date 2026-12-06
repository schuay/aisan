# aisan

aisan runs a coding agent, its state, and your repository inside a box. The box
has no network route or credentials. Model calls pass through a host-side proxy
that checks each request and adds the real credential.

```sh
python -m pip install aisan   # or: uv tool install aisan
aisan claude /path/to/repo
```

The command starts an interactive Claude Code session. `aisan codex`,
`aisan agy` and `aisan opencode` provide the same confinement:

- **No credentials in the box.** `~/.claude/.credentials.json` and host
  keychains stay inaccessible inside the box. The client sends a per-box
  placeholder, and the proxy replaces it with the host subscription login or
  the static API key selected by `--api-key`.
- **No network by default.** On Linux, the box gets its own network namespace
  with a loopback relay to the model proxy over a Unix socket; on macOS,
  Seatbelt denies `network*` and pins outbound traffic to the authenticated
  host-loopback proxy port (`aisan claude`, `aisan codex`, and `depot_tools_job`
  allow no other ports; `aisan agy` and `aisan opencode` additionally permit
  `localhost:*` TCP for their in-box local servers, which on macOS can also
  reach unauthenticated host loopback listeners while still blocking external
  IPs and DNS). `--net` opts back into host networking when a task needs it;
  credential files stay inaccessible and model calls still pass through the
  authenticated proxy.
- **Selected filesystem slices.** The repo is bound rw at its real absolute
  path, system directories ro, `$HOME` and `/tmp` isolated (tmpfs on Linux;
  `(deny default)` with a per-box scratch `TMPDIR` on macOS), and nothing else
  unless a bind spec names it. Local stdio MCP servers declared on the host
  are started inside the box, where they inherit its filesystem, cleared
  environment, and network policy; remote MCP declarations and their
  authentication state stay on the host. Only servers a bind spec names are
  started at all.

The same three commands, run on the host and then from inside the box:

<p align="center">
  <img src="https://raw.githubusercontent.com/schuay/aisan/main/docs/demo.gif" width="660"
       alt="On the host, reading the credential file, listing ~/.ssh, and fetching https://example.com all succeed. Inside an aisan box with permissions bypassed, the agent runs the same three and each one fails: no credential file, no key directory, no DNS.">
</p>

## Inspecting profiles with `--explain`

Every launcher takes `--explain`: it prints the resolved profile (including the
compiled Seatbelt SBPL policy on macOS) and the exact wrapper argv from the same
`Box` object used to launch, then exits.
Trimmed:

<p align="center">
  <img src="https://raw.githubusercontent.com/schuay/aisan/main/docs/explain.svg" width="660"
       alt="aisan claude /path/to/repo --explain: resolved binds, egress backends, and environment">
</p>

<details>
<summary>Text version</summary>

```
$ aisan claude /path/to/repo --explain

== inputs ==
  harness   claude-code
  repo      /path/to/repo
  network   own namespace (no route off the machine)

== egress backends (host half on a socket, in-box on loopback) ==
  anthropic 127.0.0.1:8713 -> /tmp/aisan-1000/proxy-59d1d1bc/anthropic.sock

== tmpfs mounts (intended writable scratch; binds below land on top) ==
  [ 39] /tmp  (2147483648)
  [ 43] /home/user  (1073741824  <- $HOME)
  [ 45] /tmp/aisan-1000  (no size)

== binds by destination (deeper wins; * marks a guard: nothing plain below) ==
  system    /usr /bin /lib /lib64 /sbin /etc /proc /dev
  [ 63] rw      * /home/user/.cache/aisan-claude/aisan-4475d1c31168
  [ 66] ro      * /home/user/.config/git/config
  [ 69] rw-root   /path/to/repo
  [ 72] ro      * /tmp/aisan-1000/proxy-59d1d1bc
  [ 75] seal-ro * /tmp/aisan-1000

== environment (the box's complete environment; --clearenv first) ==
  CLAUDE_CONFIG_DIR=/path/to/repo/.aisan-claude-state
  GIT_PAGER=cat
  HOME=/home/user
  PATH=/usr/bin
  ...
```
</details>

## User bind specs

Presets cover the harness; `--binds FILE` (repeatable, TOML) covers your
project. The keys are `ro`, `ro_optional`, `rw`, `rw_optional`, `overlay`,
`path` entries prepended to the box PATH, `mcp`, and `[proxy.<name>]`:

```toml
ro      = ["~/depot_tools"]
overlay = ["~/.cache/vpython-root.1000"]
path    = ["~/depot_tools"]
mcp     = ["v8-mcp"]
```

A missing `ro` path is skipped; a missing `rw` or `overlay` path refuses the
launch. `rw_optional` is `rw` that is skipped when missing, for one spec shared
by hosts with different applications installed. Skipping it never widens the
box, but writes to a skipped path below the box home land in tmpfs and are
discarded at exit. `ro_optional` is a second spelling of `ro`, for specs that
want the optionality written out.

The `path` key grants no filesystem access. Each entry must be covered by a
mount in the same file. `overlay` mounts a Linux overlayfs with ephemeral
in-box upper/work directories (`bwrap --overlay-src`) and is refused on macOS,
where the built-in `depot_tools` grant instead permits narrow cache lock/stamp
writes via `WriteRegex`. `include` expands other spec files in place before the
including file's keys, which makes precedence explicit.
[`examples/depot_tools.toml`](examples/depot_tools.toml) shows a complete file.

`mcp` names the host MCP servers this box may start, by server name, by the
command, or by the command's full path; `["*"]` admits every local stdio
declaration. A command admits every declaration that runs it, so name a
server launched through `npx` or `uvx` by its server name. A box whose specs name none starts none, and the launcher says
which it withheld. A host client config is one list shared by every box: an
unattended box should not gain a channel to the outside because a server was
added for interactive work.
[`examples/mcp.toml`](examples/mcp.toml) shows the interactive-only split.

`[proxy.<name>]` declares a host-side HTTP reverse proxy for a single-origin
REST tool, keeping its host config or credential outside the box while exposing
only an allowlist of `METHOD /path` routes on box loopback (`url_env`, plus
`placeholder_env` for a placeholder or per-box proxy token). Upstreams and
tokens may come from literal URLs, host environment variables, a raw
`token_file`, or dotted keys in a TOML/JSON `config_file`; declared files are
automatically protected as credentials against overlapping mounts. Set
`optional = true` to skip a proxy when its host file or environment variable is
absent. [`examples/proxy.toml`](examples/proxy.toml) shows a complete entry.

## Inspecting upstream traffic

The host proxies can send model traffic through an intercepting proxy such as
Burp Suite:

```sh
AISAN_UPSTREAM_PROXY=http://127.0.0.1:8080 \
AISAN_UPSTREAM_CA=~/burp-ca.der \
aisan claude /path/to/repo
```

`AISAN_UPSTREAM_PROXY` names an HTTP proxy, which tunnels HTTPS with CONNECT.
`AISAN_UPSTREAM_CA` adds a root certificate, PEM or DER, to the system trust
store. `--explain` shows the route under each backend. The intercepting proxy
sees the real credentials the host proxy attaches. Credential refresh and the
REAPI proxy still connect directly.

## As a library: unattended API jobs

The same mechanism supports headless workloads. A preset maps arguments to a
`BoxSpec`; `Box` compiles the spec, starts its backends, and returns the command
arguments. On Linux, the Vertex backend uses ADC impersonation to mint
short-lived tokens on the host, so batch boxes don't receive Google credentials.

Remote build clients such as Siso use plaintext HTTP/2 to a local REAPI
endpoint (via an in-box loopback relay on Linux, or a direct private `AF_UNIX`
socket and `SISO_PATH` wrapper on macOS) while the bearer stays on the host.
The proxy checks `:authority` and `:path`, adds credentials per stream, and
returns policy refusals as gRPC errors.

## Design rules

- **`BoxSpec`** is frozen, non-defaulting data. Call sites state every mount.
  `Limits` may leave resource caps unset.
- **Mounts form a tree keyed by destination.** Order in a `BoxSpec` carries no
  meaning: an ancestor is mounted before its descendants, so the deeper entry
  wins. Two entries at one path must agree, or be identity binds, where the
  stricter mode wins. A *guard* (the default for `Bind`, `Overlay`, and
  `WriteRegex`; always for `Seal`, `BindOver`, and `PinnedSymlink`) admits only
  other guards below it, so a user bind cannot reopen part of a policy mount.
  User bind files and `extra_ro` are plain. The fixed system surface (`/usr`,
  `/etc`, `/proc`, `/dev`, and the journal socket on Linux; `/System`, `/usr`,
  `/Library`, and Homebrew formula roots on macOS) is in the tree too: a bind
  at one of its paths conflicts, and a bind above one is refused because the
  sandbox mounts the surface first.
- **Credential-aware egress in both network modes.** On Linux, isolated boxes
  reach host proxies through Unix sockets and in-box loopback relays; on macOS,
  Seatbelt pins outbound TCP to the authenticated host-loopback proxy port (or
  a private Unix socket for REAPI). Interactive boxes started with `--net`
  reach authenticated host-loopback TCP listeners directly; a private runtime
  file supplies the per-session proxy token without placing it in process
  arguments.
- **Fail-closed request policy.** A policy exception denies the request. Refusal
  messages state the policy reason and omit internal callback names.
- **Presets are pure functions** from arguments to `BoxSpec` values.

The model-neutral core covers `BoxSpec`, sandbox compilation, Git bind policy,
lifecycle, inspection, backend interfaces, relays, request policy, and REAPI.
Provider adapters, client presets, interactive launchers, and MCP importers are
separate integrations.

## Requirements

- Python 3.12 or newer on Linux or macOS.
- **Linux:** `bubblewrap` (`bwrap`) with unprivileged user namespaces enabled
  for the invoking user (some distributions restrict them by default).
  `systemd-run --user` is optional: cgroup limits are skipped when the command
  is absent, or disabled explicitly with `Limits(use_cgroup=False)`. `aisan agy`
  reads the host login from the Secret Service keyring via `/usr/bin/python3`
  with PyGObject and libsecret.
- **macOS:** Built-in Seatbelt (`/usr/bin/sandbox-exec`). `aisan claude` and
  `aisan agy` read host OAuth logins from the macOS Login Keychain before
  launch (falling back to their credential files) while denying `SecurityServer`
  and `securityd` inside the box (the opt-in `security-server` grant permits
  `SecurityServer` alone). Because Seatbelt stages read-only
  `PinnedSymlink` placeholders inside the per-repository state directory rather
  than a private mount namespace, concurrent macOS sessions of one
  `(client, repository)` share those placeholders, including the placeholder
  login: such sessions use one proxy token, so each can reach the others'
  proxies. A host lock under `private_root()` tracks the sessions, and the last
  one to exit removes the placeholders.
  Harnesses that run an in-box local server (`aisan agy` and `aisan opencode`)
  print a stderr launch warning on macOS because permitting `localhost:*` TCP
  also makes unauthenticated host loopback TCP services reachable. Linux-specific
  primitives (`overlay` binds, general `BindOver` file shadowing outside managed
  state directories, cgroup resource limits, PID namespaces, and
  `VertexBackend`) are not available on macOS; presets use `PinnedSymlink`,
  `WriteRegex`, scratch `XDG_CACHE_HOME`/`NPM_CONFIG_CACHE` redirection, and
  anti-rename rules on `.git` steering files instead.
- Interactive sessions require the corresponding host CLI (`claude`, `codex`,
  `agy`, or `opencode`) to be installed and already logged in.
- RBE/V8 use additionally requires the relevant siso/depot_tools environment
  and `luci-auth`.
- Vertex credential minting (Linux) requires the `google-auth` extra and
  Application Default Credentials.

Boxes have no general network access by default. Interactive `claude`, `codex`,
`agy`, and `opencode` sessions accept `--net` before the literal `--` to allow
host networking. That exposes the internet, LAN/VPN routes, and host-local
services; configured model credentials stay inaccessible inside the box and
model calls still pass through authenticated host proxies.

## Installation

```sh
python -m pip install aisan
```

For Vertex credential minting:

```sh
python -m pip install 'aisan[google-auth]'
```

This installs one human-facing command with inspection and interactive
subcommands:

```sh
aisan explain --help
aisan claude /path/to/repo
aisan codex /path/to/repo
aisan agy /path/to/repo
aisan opencode /path/to/repo
aisan codex /path/to/repo --net
```

Launcher options come before a literal `--`; arguments after it are passed to
the underlying client unchanged.

Codex uses its built-in OpenAI provider through the host proxy, including model
discovery and Daybreak controls for entitled accounts. The launcher imports the
host's boolean `daybreak` preference alongside model and reasoning choices.
Responses use inspected HTTP JSON/SSE; WebSocket attempts receive HTTP 426, and
request compression is disabled. Context compaction runs through `/responses`.

Antigravity CLI (`agy`) runs on the host's Google consumer login. The box holds
a placeholder login in a per-repository state directory selected with
`--gemini_dir`; the host's `~/.gemini` is not mounted. The proxy permits the
Cloud Code methods and request shapes measured from agy 1.5.11, and refuses
account-setting writes and trajectory analytics. Web search executes on the
upstream and is permitted only with `--net`. `CLOUD_CODE_URL`,
`USER_INFO_OVERRIDE_URL`, `--gemini_dir` and the token file are undocumented
client internals, so a client update can break the route.

agy has no setting that stops its other calls: it contacts Google's telemetry,
configuration and profile hosts directly. Without `--net` those calls fail.
With `--net` they carry the box's proxy token, which those hosts reject, but
the telemetry payload is uploaded before the refusal. Commands the agent runs
can reach agy's local language server; it refused a request to change the
Cloud Code route from there, by its own check rather than aisan's, and the
route carries only the box's token either way.

OpenCode selects `model` from the host config, then the most recent model in
`$XDG_STATE_HOME/opencode/model.json` (default `~/.local/state/opencode`).
`--provider` and `--model` override `AISAN_OPENCODE_PROVIDER` and
`AISAN_OPENCODE_MODEL`, which override that preference. With no preference,
the launcher requires an explicit selection. All launches use a private server
(`--standalone`) so they cannot collide with the host background service.

Custom providers use the selected host `opencode.json` or `.jsonc`:

```sh
aisan opencode /path/to/repo --provider local --model example-model --no-upstream-auth
```

The tested custom-provider client is OpenCode v2.0.29. A legacy `provider`
definition must use `npm: "@ai-sdk/openai-compatible"`, an HTTP(S)
`options.baseURL`, and an explicit selected model, for example:

```json
{
  "provider": {
    "local": {
      "npm": "@ai-sdk/openai-compatible",
      "options": {"baseURL": "http://inference.example:8080/v1"},
      "models": {
        "example-model": {
          "name": "Example Model",
          "limit": {"context": 16384, "output": 2048}
        }
      }
    }
  }
}
```

Set budgets for the server's loaded context allocation. Architectural context
capacity can be larger; aisan neither probes nor changes the server allocation.
An optional model `id` maps the selected key to an upstream model name. Only
text input/output and client-side tools are supported. Native V2 `providers`
import and other SDKs are unsupported.

`OPENCODE_CONFIG` selects a host file; otherwise aisan chooses `opencode.json`
before `opencode.jsonc` under `$XDG_CONFIG_HOME/opencode` (default
`~/.config/opencode`). It does not merge repository or inline host config into
upstream routing. `--upstream`, then `AISAN_OPENCODE_UPSTREAM`, overrides the
host `options.baseURL`; the fetched catalog supplies the final fallback.
Interpolation, URL userinfo, queries, and fragments are refused. Host keys,
headers, and arbitrary request options are never imported.

`--no-upstream-auth` skips host credential reads and sends no Authorization
header upstream. The default still requires a static key in host `auth.json`.
Shared networking (`--net`) always authenticates clients to the proxy, but also
allows direct host/LAN connections. Isolated networking confines model traffic
to the proxy. Launches use `--standalone --auto`; custom providers select the same
model for title generation, which can add a concurrent request.

`aisan opencode ... --explain` reads config/catalog files and reports the route
origin, source, model budgets, ignored fields, and auth mode. It never reads
`auth.json`, contacts the upstream, or starts OpenCode. Backend construction and
`client_env()` remain file-free for programmatic callers.

The optional external-server test requires `AISAN_TEST_OLLAMA_URL`,
`AISAN_TEST_OLLAMA_MODEL`, `AISAN_TEST_OLLAMA_CONTEXT`, and
`AISAN_TEST_OLLAMA_OUTPUT`. Set them for your deployment; the repository's
examples and fake-server tests use invented values.

`--grant NAME` adds a named grant: the mounts, PATH entries and environment
some tree needs inside a box with no network route.

```sh
aisan claude /path/to/v8 --grant depot_tools
```

The `depot_tools` grant finds the checkout through `autoninja`, confines writes
to the vpython cache (`Overlay` on Linux; lock/stamp `WriteRegex` on macOS) and
the `git cl upload` description backup in the checkout root, and disables
network-dependent updates, telemetry, and presubmit checks.
These environment settings require a grant because bind files contain paths
only. Grants apply before `--binds`, so user files retain precedence.

The macOS-only `security-server` grant permits Mach lookups of
`com.apple.SecurityServer` and requires `--net`. TLS clients that read the
system trust store through the legacy Keychain API need it; depot_tools'
bundled Python is one, so `git cl` cannot reach Gerrit without it. It adds no
file access. The Keychain databases stay outside the box, and a mount that
would expose them is refused, but they are then the only barrier between the
box and Keychain items.

The macOS-only `samply` grant lets `samply record` run in the box. samply's
launcher receives the profiled process's task port over a bootstrap service
named `org.rust-lang.ipc-channel.<random>`; the grant permits registering and
looking up names with that prefix. It adds no file access and works without
`--net`. The prefix is shared by the login session, so two boxes that both hold
the grant can agree on a name and exchange Mach ports, file descriptors
included. Grant it to profiling sessions only.

Runtime dependencies are limited to `aiohttp` and `h2`. The Google credential
chain is optional. A boundary test walks the package AST and fails when a module
imports an undeclared third-party dependency.

### Local checks

Prepare the development environment while network access is available:

```sh
uv sync
```

Enable the repository's offline pre-commit checks with:

```sh
git config core.hooksPath .githooks
```

The hook runs staged-file checks with `uv run --offline --no-sync`: committing
does not resolve, install, update, or download dependencies. The checks do not
rewrite files; run Ruff or `scripts/add-license-headers.py` explicitly to apply
a reported fix.

## Plugin commands

Out-of-tree commands register in the `aisan.commands` entry point group:

```toml
[project.entry-points."aisan.commands"]
jetski = "aisan_corp.cli.jetski:main"
```

Installed alongside aisan, they are dispatched by name and need no wrapper
binary of their own:

```sh
uv tool install aisan --with git+ssh://example.com/aisan-corp
aisan jetski /path/to/repo
```

The contract is the one the built-in launchers already follow: a callable
taking the tokens after the command name and returning an exit status, with
`LaunchRefused` handled by the dispatcher. Everything else a plugin imports
from `aisan` is internal and may change between versions.

The dispatcher enforces four rules:

- **Plugins can't override built-ins.** Claims on `agy`, `claude`, `codex`,
  `opencode`, or `explain` are refused and reported.
- **Discovery costs nothing on the built-in path.** The group is read only when
  the first token names no built-in, and when help is printed. `aisan claude`
  scans no metadata and imports no plugin.
- **Plugin failures are isolated.** A failed import names the plugin and leaves
  other commands working.
- **Duplicate names resolve by provider name.** The losing plugin is reported.

Plugins that build boxes should support `--explain` and print the resolved
profile like built-in launchers. Aisan's read-only runtime binds also make
plugins installed in the same environment readable inside boxes with egress.

## Relationship to sandbox-runtime

[Anthropic's sandbox-runtime](https://github.com/anthropic-experimental/sandbox-runtime)
is a general-purpose cross-platform wrapper for confining individual agent
commands; aisan confines the whole harness, its state directory, and the
repository together on Linux (`bubblewrap`) and macOS (`sandbox-exec`),
combining explicit mount/path-tree composition, `.git` steering-file
protection, and credential-aware transports such as authenticated model proxies
and the plaintext HTTP/2 REAPI proxy.

## Status

Pre-1.0. Treat the API as unstable.

## License

MIT (see [LICENSE](LICENSE)).
