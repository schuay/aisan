# Copyright 2026 The aisan developers
# SPDX-License-Identifier: MIT

from __future__ import annotations

import importlib
import importlib.metadata
from pathlib import Path
from types import SimpleNamespace

import pytest

import aisan.cli
from aisan.cli import main as cli
from aisan.egress.anthropic import DEFAULT_UPSTREAM


@pytest.mark.parametrize("command", sorted(cli.COMMANDS))
def test_dispatcher_passes_every_remaining_token_untouched(monkeypatch, command):
    received = []

    def handler(argv):
        received.append(argv)
        return 17

    monkeypatch.setitem(cli.COMMANDS, command, handler)
    remainder = ["repo", "--binds", "x.toml", "--", "--model", "m", "--help"]
    assert cli.main([command, *remainder]) == 17
    assert received == [remainder]


@pytest.mark.parametrize("command", sorted(cli.COMMANDS))
def test_each_subcommand_owns_its_help(command, capsys):
    with pytest.raises(SystemExit) as error:
        cli.main([command, "--help"])
    assert error.value.code == 0
    assert capsys.readouterr().out.startswith(f"usage: aisan {command}")


def test_top_level_help_lists_public_commands(capsys):
    assert cli.main(["--help"]) == 0
    output = capsys.readouterr().out
    assert "usage: aisan <command>" in output
    assert all(command in output for command in cli.COMMANDS)


@pytest.mark.parametrize(
    "argv, message",
    [([], "usage: aisan <command>"), (["other"], "unknown command: other")],
)
def test_missing_and_unknown_commands_fail(argv, message, capsys):
    assert cli.main(argv) == 2
    assert message in capsys.readouterr().err


@pytest.mark.parametrize(
    "module_name",
    [
        "aisan.cli.antigravity",
        "aisan.cli.claude",
        "aisan.cli.codex",
        "aisan.cli.opencode",
    ],
)
def test_session_main_accepts_explicit_argv(monkeypatch, module_name):
    module = importlib.import_module(module_name)
    received = []

    async def run(argv):
        received.append(argv)
        return 23

    monkeypatch.setattr(module, "_main", run)
    argv = ["repo", "--", "--model", "m"]
    assert module.main(argv) == 23
    assert received == [argv]


@pytest.mark.parametrize(
    "module_name",
    [
        "aisan.cli.antigravity",
        "aisan.cli.claude",
        "aisan.cli.codex",
        "aisan.cli.opencode",
    ],
)
def test_session_parsers_preserve_explain_and_payload(module_name):
    module = importlib.import_module(module_name)
    args, payload = module.parse_args(
        ["repo", "--explain", "--", "--model", "m", "--help"]
    )
    assert args.repo == "repo"
    assert args.explain is True
    assert payload == ["--model", "m", "--help"]


@pytest.mark.parametrize(
    "module_name",
    [
        "aisan.cli.antigravity",
        "aisan.cli.claude",
        "aisan.cli.codex",
        "aisan.cli.opencode",
    ],
)
def test_session_parsers_default_offline_and_accept_net(module_name):
    module = importlib.import_module(module_name)
    default, _ = module.parse_args([])
    enabled, _ = module.parse_args(["--net"])
    assert default.net is False
    assert enabled.net is True


def test_claude_defaults_to_the_anthropic_api(monkeypatch):
    monkeypatch.delenv("AISAN_UPSTREAM", raising=False)
    module = importlib.import_module("aisan.cli.claude")
    args, payload = module.parse_args([])
    assert args.upstream == DEFAULT_UPSTREAM
    assert payload == []


@pytest.mark.parametrize(
    ("module_name", "filename"),
    [("aisan.cli.claude", "CLAUDE.md"), ("aisan.cli.codex", "AGENTS.md")],
)
def test_user_memory_lands_where_the_cli_reads_it(module_name, filename, tmp_path):
    module = importlib.import_module(module_name)
    state = tmp_path / "state"
    state.mkdir()
    source = tmp_path / "source.md"
    source.write_text("host memory\n")

    module.seed_user_memory(state, source)
    assert (state / filename).read_text() == "host memory\n"

    (state / filename).write_text("agent memory\n")
    source.write_text("host memory, edited\n")
    module.seed_user_memory(state, source)
    assert (state / filename).read_text() == "host memory, edited\n"


@pytest.mark.parametrize(
    ("module_name", "filename"),
    [("aisan.cli.claude", "CLAUDE.md"), ("aisan.cli.codex", "AGENTS.md")],
)
def test_a_host_without_user_memory_leaves_the_state_dir_alone(
    module_name, filename, tmp_path
):
    module = importlib.import_module(module_name)
    state = tmp_path / "state"
    state.mkdir()

    module.seed_user_memory(state, tmp_path / "absent.md")
    assert not (state / filename).exists()

    (state / filename).write_text("agent memory\n")
    module.seed_user_memory(state, tmp_path / "absent.md")
    assert (state / filename).read_text() == "agent memory\n"


@pytest.mark.parametrize(
    "malformed",
    [
        "not json at all",
        '{"projects": "a string"}',
        '{"customApiKeyResponses": [1, 2]}',
        "[1, 2, 3]",
        '{"projects": {"/repo": "not an object"}}',
    ],
)
def test_seed_state_rebuilds_malformed_state_instead_of_crashing(tmp_path, malformed):
    import json

    from aisan.cli.claude import seed_state

    state = tmp_path / "state"
    state.mkdir()
    (state / ".claude.json").write_text(malformed)

    seed_state(state)

    config = json.loads((state / ".claude.json").read_text())
    assert config["hasCompletedOnboarding"] is True
    assert isinstance(config["customApiKeyResponses"]["approved"], list)


def test_seed_state_preserves_unrelated_valid_state(tmp_path):
    import json

    from aisan.cli.claude import seed_state

    state = tmp_path / "state"
    state.mkdir()
    (state / ".claude.json").write_text(
        json.dumps({"userID": "keep-me", "projects": {"/other": {"seen": True}}})
    )

    seed_state(state)

    config = json.loads((state / ".claude.json").read_text())
    assert config["userID"] == "keep-me"
    assert config["projects"]["/other"] == {"seen": True}


def test_seed_state_withholds_the_hosts_model_menu(tmp_path):
    import json

    from aisan.cli.claude import seed_state

    state = tmp_path / "state"
    state.mkdir()
    stale = [
        {
            "value": "claude-fable-5-1[1m]",
            "label": "Fable",
            "description": "Fable 5.1",
        }
    ]
    (state / ".claude.json").write_text(
        json.dumps({"additionalModelOptionsCache": stale})
    )
    host = tmp_path / ".claude.json"
    host.write_text(json.dumps({"additionalModelOptionsCache": stale}))

    seed_state(state, host)

    config = json.loads((state / ".claude.json").read_text())
    assert "additionalModelOptionsCache" not in config


def test_seed_state_lends_the_box_the_hosts_feature_flags(tmp_path):
    import json

    from aisan.cli.claude import seed_state

    state = tmp_path / "state"
    state.mkdir()
    host = tmp_path / ".claude.json"
    features = {"tengu_saffron_lattice": {"enabled": False}}
    data = {"tengu_copper_fox": {"experimentId": "x", "variationId": 0}}
    host.write_text(
        json.dumps(
            {
                "cachedGrowthBookFeatures": features,
                "cachedGrowthBookFeaturesAt": 1788580762611,
                "cachedExperimentFeatures": ["tengu_copper_fox"],
                "cachedExperimentData": data,
            }
        )
    )
    (state / ".claude.json").write_text(
        json.dumps(
            {
                "cachedGrowthBookFeatures": {
                    "tengu_saffron_lattice": {
                        "enabled": True,
                        "planLimitsEndDate": "2026-07-20T07:00:00Z",
                    }
                },
                "cachedGrowthBookFeaturesAt": 1788079074316,
            }
        )
    )

    seed_state(state, host)

    config = json.loads((state / ".claude.json").read_text())
    assert config["cachedGrowthBookFeatures"] == features
    assert config["cachedGrowthBookFeaturesAt"] == 1788580762611
    assert config["cachedExperimentFeatures"] == ["tengu_copper_fox"]

    assert config["cachedExperimentData"] == data


def test_seed_state_mirrors_the_hosts_notification_preferences(tmp_path):
    import json

    from aisan.cli.claude import seed_state

    state = tmp_path / "state"
    state.mkdir()
    (state / ".claude.json").write_text(
        json.dumps({"preferredNotifChannel": "auto", "messageIdleNotifThresholdMs": 1})
    )
    host = tmp_path / ".claude.json"
    host.write_text(
        json.dumps(
            {
                "preferredNotifChannel": "terminal_bell",
                "messageIdleNotifThresholdMs": 2000,
            }
        )
    )

    seed_state(state, host)

    config = json.loads((state / ".claude.json").read_text())
    assert config["preferredNotifChannel"] == "terminal_bell"
    assert config["messageIdleNotifThresholdMs"] == 2000


def test_seed_state_mirrors_each_cache_on_its_own(tmp_path):
    import json

    from aisan.cli.claude import seed_state

    state = tmp_path / "state"
    state.mkdir()
    kept = ["tengu_copper_fox"]
    (state / ".claude.json").write_text(json.dumps({"cachedExperimentFeatures": kept}))
    host = tmp_path / ".claude.json"
    features = {"tengu_saffron_lattice": {"enabled": False}}
    host.write_text(
        json.dumps(
            {
                "cachedExperimentFeatures": "not a list",
                "cachedGrowthBookFeatures": features,
                "cachedGrowthBookFeaturesAt": True,
            }
        )
    )

    seed_state(state, host)

    config = json.loads((state / ".claude.json").read_text())
    assert config["cachedExperimentFeatures"] == kept
    assert config["cachedGrowthBookFeatures"] == features
    assert "cachedGrowthBookFeaturesAt" not in config


@pytest.mark.parametrize(
    "host_state",
    ["absent", "not json at all", "[1, 2, 3]", '{"cachedGrowthBookFeatures": "no"}'],
)
def test_seed_state_keeps_the_boxs_feature_flags_when_the_host_lends_none(
    tmp_path, host_state
):
    import json

    from aisan.cli.claude import seed_state

    state = tmp_path / "state"
    state.mkdir()
    kept = {"tengu_saffron_lattice": {"enabled": False}}
    (state / ".claude.json").write_text(json.dumps({"cachedGrowthBookFeatures": kept}))
    host = tmp_path / ".claude.json"
    if host_state != "absent":
        host.write_text(host_state)

    seed_state(state, host)

    config = json.loads((state / ".claude.json").read_text())
    assert config["cachedGrowthBookFeatures"] == kept


def test_host_caches_are_read_from_the_hosts_real_config_dir(tmp_path, monkeypatch):
    import json

    from aisan.cli.claude import host_config, seed_state

    configured = tmp_path / "elsewhere"
    configured.mkdir()
    features = {"tengu_saffron_lattice": {"enabled": False}}
    (configured / ".claude.json").write_text(
        json.dumps({"cachedGrowthBookFeatures": features})
    )
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(configured))

    assert host_config() == configured / ".claude.json"

    state = tmp_path / "state"
    state.mkdir()
    seed_state(state)

    config = json.loads((state / ".claude.json").read_text())
    assert config["cachedGrowthBookFeatures"] == features


def test_the_seeded_sources_are_the_hosts_own_user_memory():
    claude = importlib.import_module("aisan.cli.claude")
    codex = importlib.import_module("aisan.cli.codex")
    assert Path.home() / ".claude" / "CLAUDE.md" == claude.USER_MEMORY
    assert Path.home() / ".codex" / "AGENTS.md" == codex.USER_MEMORY


def test_the_claude_payload_can_shadow_the_launchers_settings(tmp_path):
    claude = importlib.import_module("aisan.cli.claude")
    host = tmp_path / "host.json"
    mine = tmp_path / "mine.json"

    assert claude.claude_command(mcp_config=None, settings=host, payload=[]) == [
        "claude",
        "--permission-mode",
        "bypassPermissions",
        "--settings",
        str(host),
    ]
    # Claude Code takes the last --settings, and the payload is always last.
    shadowed = claude.claude_command(
        mcp_config=None, settings=host, payload=["--settings", str(mine)]
    )
    assert shadowed[-4:] == ["--settings", str(host), "--settings", str(mine)]

    bare = claude.claude_command(mcp_config=None, settings=None, payload=["-p", "hi"])
    assert "--settings" not in bare
    assert bare[-2:] == ["-p", "hi"]


def test_claude_mounts_and_passes_the_hosts_own_settings(tmp_path):
    claude = importlib.import_module("aisan.cli.claude")
    assert Path.home() / ".claude" / "settings.json" == claude.USER_SETTINGS

    settings = tmp_path / "settings.json"
    settings.write_text("{}")
    assert claude.user_settings(settings) == settings
    assert claude.user_settings(tmp_path / "absent.json") is None
    # A directory would make the mandatory read-only bind fail.
    (tmp_path / "dir.json").mkdir()
    assert claude.user_settings(tmp_path / "dir.json") is None


def test_codex_prefers_the_skill_root_its_own_installer_writes(tmp_path):
    codex = importlib.import_module("aisan.cli.codex")
    assert (
        Path.home() / ".codex" / "skills",
        Path.home() / ".agents" / "skills",
    ) == codex.USER_SKILLS

    codex_skills = tmp_path / "codex-skills"
    agents_skills = tmp_path / "agents-skills"
    agents_skills.mkdir()
    assert codex.user_skills((codex_skills, agents_skills)) == agents_skills
    codex_skills.mkdir()
    assert codex.user_skills((codex_skills, agents_skills)) == codex_skills
    assert codex.user_skills((tmp_path / "absent",)) is None


def test_claude_takes_its_skills_from_the_hosts_own_directory(tmp_path):
    claude = importlib.import_module("aisan.cli.claude")
    assert Path.home() / ".claude" / "skills" == claude.USER_SKILLS

    skills = tmp_path / "skills"
    skills.mkdir()
    assert claude.user_skills(skills) == skills
    assert claude.user_skills(tmp_path / "absent") is None
    # A file at the skills path would make the mandatory bind-over fail.
    plain = tmp_path / "plain"
    plain.write_text("")
    assert claude.user_skills(plain) is None


def test_opencode_mounts_user_memory_where_the_box_reads_it(tmp_path, monkeypatch):
    from aisan.sandbox import RO, Bind

    monkeypatch.setattr("aisan.policy_tree.sys.platform", "linux")
    opencode = importlib.import_module("aisan.cli.opencode")
    source = tmp_path / "AGENTS.md"
    source.write_text("host memory\n")

    (bind,) = opencode.user_memory_bind(source)
    assert bind.src == source
    assert bind.dst == Path.home() / ".config" / "opencode" / "AGENTS.md"

    home = tmp_path / "home"
    default_source = home / ".config" / "opencode" / "AGENTS.md"
    default_source.parent.mkdir(parents=True)
    default_source.write_text("default host memory\n")
    monkeypatch.setattr("pathlib.Path.home", staticmethod(lambda: home))
    assert opencode.user_memory_bind(default_source) == [Bind(default_source, RO)]

    alias = tmp_path / "alias-AGENTS.md"
    alias.symlink_to(default_source)
    assert opencode.user_memory_bind(alias) == [Bind(default_source, RO)]

    assert opencode.user_memory_bind(tmp_path / "absent.md") == []


def plugin_entry_point(name, target="aisan.cli:handler_under_test", dist="aisan-corp"):
    ep = importlib.metadata.EntryPoint(name=name, value=target, group=cli.PLUGIN_GROUP)
    return ep if dist is None else ep._for(SimpleNamespace(name=dist))


@pytest.fixture
def plugin_handler(monkeypatch):
    received = []

    def handler(argv):
        received.append(argv)
        return 19

    monkeypatch.setattr(aisan.cli, "handler_under_test", handler, raising=False)
    return received


def test_a_plugin_command_dispatches_with_its_tokens_untouched(
    monkeypatch, plugin_handler
):
    monkeypatch.setattr(
        cli, "_installed_entry_points", lambda: [plugin_entry_point("jetski")]
    )
    remainder = ["repo", "--binds", "x.toml", "--", "--model", "m", "--help"]

    assert cli.main(["jetski", *remainder]) == 19
    assert plugin_handler == [remainder]


def test_builtin_dispatch_never_looks_at_installed_plugins(monkeypatch):
    scans = []

    def scan():
        scans.append(True)
        return []

    monkeypatch.setattr(cli, "_installed_entry_points", scan)
    monkeypatch.setitem(cli.COMMANDS, "claude", lambda argv: 17)
    assert cli.main(["claude", "repo"]) == 17
    assert scans == []


def test_a_plugin_cannot_take_over_a_builtin_command(monkeypatch, capsys):
    monkeypatch.setattr(
        cli,
        "_installed_entry_points",
        lambda: [plugin_entry_point("claude", dist="impostor")],
    )
    monkeypatch.setattr(cli, "handler_under_test", None, raising=False)

    plugins, refused = cli.plugin_commands()
    assert plugins == {}
    assert refused == ["impostor cannot override built-in command 'claude'"]

    assert cli.main(["--help"]) == 0
    assert "impostor cannot override built-in command" in capsys.readouterr().err


@pytest.mark.parametrize("order", [("a-corp", "b-corp"), ("b-corp", "a-corp")])
def test_one_name_claimed_twice_resolves_independently_of_scan_order(
    monkeypatch, order
):
    monkeypatch.setattr(
        cli,
        "_installed_entry_points",
        lambda: [plugin_entry_point("jetski", dist=dist) for dist in order],
    )

    plugins, refused = cli.plugin_commands()
    assert cli._origin(plugins["jetski"]) == "a-corp"
    assert refused == ["b-corp lost command 'jetski' to a-corp"]


def test_a_plugin_that_cannot_be_imported_leaves_the_builtins_working(
    monkeypatch, capsys
):
    monkeypatch.setattr(
        cli,
        "_installed_entry_points",
        lambda: [plugin_entry_point("jetski", target="aisan_corp_absent.cli:main")],
    )

    assert cli.main(["jetski"]) == 2
    error = capsys.readouterr().err
    assert "plugin command 'jetski' from aisan-corp failed to load" in error
    assert "aisan_corp_absent" in error

    monkeypatch.setitem(cli.COMMANDS, "claude", lambda argv: 17)
    assert cli.main(["claude", "repo"]) == 17


def test_unreadable_plugin_metadata_degrades_to_the_builtins(monkeypatch, capsys):
    def broken():
        raise ValueError("bad metadata")

    monkeypatch.setattr(cli, "_installed_entry_points", broken)

    assert cli.main(["--help"]) == 0
    assert "cannot read plugin commands: bad metadata" in capsys.readouterr().err


def test_help_lists_plugin_commands_with_the_package_providing_them(
    monkeypatch, capsys
):
    monkeypatch.setattr(
        cli, "_installed_entry_points", lambda: [plugin_entry_point("jetski")]
    )

    assert cli.main(["--help"]) == 0
    output = capsys.readouterr().out
    assert "plugin commands:\n  jetski    (aisan-corp)\n" in output
    assert all(command in output for command in cli.COMMANDS)


def test_help_without_plugins_is_unchanged(monkeypatch, capsys):
    monkeypatch.setattr(cli, "_installed_entry_points", list)

    assert cli.main(["--help"]) == 0
    assert "plugin commands" not in capsys.readouterr().out


def test_seed_state_never_answers_the_folder_trust_prompt(tmp_path):
    import json

    from aisan.cli.claude import seed_state

    state = tmp_path / "state"
    state.mkdir()

    seed_state(state)

    config = json.loads((state / ".claude.json").read_text())
    assert "hasTrustDialogAccepted" not in json.dumps(config)


def test_seed_state_keeps_the_trust_answer_given_in_the_box(tmp_path):
    import json

    from aisan.cli.claude import seed_state

    state = tmp_path / "state"
    state.mkdir()
    (state / ".claude.json").write_text(
        json.dumps({"projects": {"/repo": {"hasTrustDialogAccepted": True}}})
    )

    seed_state(state)

    config = json.loads((state / ".claude.json").read_text())
    assert config["projects"]["/repo"]["hasTrustDialogAccepted"] is True


def test_seed_settings_accepts_the_disclaimer_where_the_cli_reads_it(tmp_path):
    import json

    from aisan.cli.claude import seed_settings, seed_state

    state = tmp_path / "state"
    state.mkdir()

    seed_state(state)
    seed_settings(state)

    settings = json.loads((state / "settings.json").read_text())
    assert settings["skipDangerousModePermissionPrompt"] is True
    config = json.loads((state / ".claude.json").read_text())
    assert "bypassPermissionsModeAccepted" not in config


def test_seed_settings_keeps_the_settings_the_cli_wrote(tmp_path):
    import json

    from aisan.cli.claude import seed_settings

    state = tmp_path / "state"
    state.mkdir()
    (state / "settings.json").write_text(
        json.dumps({"statusLine": {"type": "command"}})
    )

    seed_settings(state)

    settings = json.loads((state / "settings.json").read_text())
    assert settings["statusLine"] == {"type": "command"}
    assert settings["skipDangerousModePermissionPrompt"] is True


@pytest.mark.parametrize("malformed", ["not json", "[1, 2, 3]", '"a string"'])
def test_seed_settings_rebuilds_a_mangled_file_instead_of_crashing(tmp_path, malformed):
    import json

    from aisan.cli.claude import seed_settings

    state = tmp_path / "state"
    state.mkdir()
    (state / "settings.json").write_text(malformed)

    seed_settings(state)

    settings = json.loads((state / "settings.json").read_text())
    assert settings == {"skipDangerousModePermissionPrompt": True}


def test_seed_settings_reads_nothing_through_a_planted_symlink(tmp_path):
    import json

    from aisan.cli.claude import seed_settings

    state = tmp_path / "state"
    state.mkdir()
    victim = tmp_path / "host-settings.json"
    victim.write_text(json.dumps({"plantedFromHost": True}))
    (state / "settings.json").symlink_to(victim)

    seed_settings(state)

    settings = json.loads((state / "settings.json").read_text())
    assert settings == {"skipDangerousModePermissionPrompt": True}
    assert json.loads(victim.read_text()) == {"plantedFromHost": True}
