"""Lemonade and Open WebUI as planners: OpenAI-compatible servers on this
computer, so the screen can stay local and no paid key is needed."""

import asyncio

import httpx
import pytest
from test_providers_plus import FRAME, collect, offline, server, sse  # noqa: F401 (fixtures)

from freefall import cli
from freefall.cli import _key_vendor, _local_servers, _local_up, doctor_fixes
from freefall.config import Config, load_config
from freefall.providers import get_provider

ALL_OK = [("Screen Recording", "ok", ""), ("Accessibility", "ok", "")]
LOCAL_KEYS = ("LEMONADE_API_KEY", "OPENWEBUI_API_KEY", "OPEN_WEBUI_API_KEY")


@pytest.fixture(autouse=True)
def no_local_keys(monkeypatch):
    for name in LOCAL_KEYS:
        monkeypatch.delenv(name, raising=False)
    for name in ("FREEFALL_LEMONADE_BASE_URL", "FREEFALL_OPENWEBUI_BASE_URL"):
        monkeypatch.delenv(name, raising=False)


def test_defaults_point_at_each_servers_own_port():
    assert get_provider("lemonade:Gemma-3-4b-it-GGUF", Config()).base_url == "http://localhost:13305/v1"
    assert get_provider("openwebui:llama3.2-vision", Config()).base_url == "http://localhost:3000/api"


def test_base_url_env_override(monkeypatch):
    monkeypatch.setenv("FREEFALL_OPENWEBUI_BASE_URL", "http://127.0.0.1:8080/api/")
    assert get_provider("openwebui:m", Config()).base_url == "http://127.0.0.1:8080/api"


def test_lemonade_sends_no_key_unless_one_is_set(monkeypatch):
    assert "authorization" not in get_provider("lemonade:m", Config()).headers()
    monkeypatch.setenv("LEMONADE_API_KEY", "lem-secret")
    assert get_provider("lemonade:m", Config()).headers()["authorization"] == "Bearer lem-secret"


@pytest.mark.parametrize("env", ["OPENWEBUI_API_KEY", "OPEN_WEBUI_API_KEY"])
def test_openwebui_uses_its_own_key(monkeypatch, env):
    monkeypatch.setenv(env, "sk-owui")
    # Not the generic compatible key: a key meant for another server never goes here.
    monkeypatch.setenv("OPENAI_COMPATIBLE_API_KEY", "other")
    assert get_provider("openwebui:m", Config()).headers()["authorization"] == "Bearer sk-owui"


def test_only_openwebui_counts_as_needing_a_key():
    assert _key_vendor("lemonade:m") is None
    assert _key_vendor("openwebui:m") == "openwebui"
    assert _key_vendor("structured:openwebui:m") == "openwebui"


def test_openwebui_streams_from_its_api_path(offline, server, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setenv("OPENWEBUI_API_KEY", "sk-owui")
    conf = tmp_path / "c.toml"
    conf.write_text(f'[base_urls]\nopenwebui = "{server.url}/api"\n')
    server.routes[("POST", "/api/chat/completions")] = lambda body: sse(
        {"choices": [{"delta": {"content": "click 1 2\n"}}]},
        {"choices": [], "usage": {"prompt_tokens": 9, "completion_tokens": 4}},
    )
    p = get_provider("openwebui:llama3.2-vision", load_config(conf))
    assert collect(p, images=[FRAME]) == "click 1 2\n"
    req = server.requests[0]
    assert req["headers"]["authorization"] == "Bearer sk-owui"
    assert req["body"]["model"] == "llama3.2-vision"
    assert req["body"]["messages"][-1]["content"][0]["type"] == "image_url"
    assert "think" not in req["body"] and "reasoning_effort" not in req["body"]
    assert (p.timing.input_tokens, p.timing.output_tokens) == (9, 4)


def test_lemonade_streams_from_v1(offline, server, tmp_path):  # noqa: F811
    conf = tmp_path / "c.toml"
    conf.write_text(f'[base_urls]\nlemonade = "{server.url}/v1"\n')
    server.routes[("POST", "/v1/chat/completions")] = lambda body: sse(
        {"choices": [{"delta": {"content": "scroll down\n"}}]}
    )
    p = get_provider("lemonade:Qwen2.5-VL-7B-Instruct-GGUF", load_config(conf))
    assert collect(p) == "scroll down\n"
    assert "authorization" not in {k.lower() for k in server.requests[0]["headers"]}


def _probe(cfg, handler):
    return dict(asyncio.run(_local_servers(cfg, transport=httpx.MockTransport(handler))))


def test_doctor_probe_names_the_missing_openwebui_key():
    def handler(request):
        if request.url.port == 3000:
            return httpx.Response(401, json={"detail": "Not authenticated"})
        return httpx.Response(200, json={"data": [{"id": "m"}]})

    cfg = Config()
    status = _probe(cfg, handler)
    assert status["openwebui"] == "needs a key (http://localhost:3000/api): set OPENWEBUI_API_KEY"
    assert status["lemonade"] == "reachable at http://localhost:13305/v1 (1 models)"
    assert "openwebui" not in _local_up(list(status.items()))


def test_doctor_probe_sends_the_key_it_has(monkeypatch):
    monkeypatch.setenv("OPENWEBUI_API_KEY", "sk-owui")
    seen = {}

    def handler(request):
        seen[request.url.port] = request.headers.get("authorization")
        return httpx.Response(200, json={"data": [{"id": "m"}]})

    status = _probe(Config(), handler)
    assert seen[3000] == "Bearer sk-owui"
    assert seen[13305] is None and seen[11434] is None  # keys go only to their own server
    assert {"openwebui", "lemonade"} <= _local_up(list(status.items()))


def test_doctor_fix_for_openwebui_without_a_key():
    fixes = doctor_fixes(ALL_OK, set(), {"openwebui"}, Config(provider="openwebui:m", decider="local"))
    assert len(fixes) == 1 and "OPENWEBUI_API_KEY" in fixes[0]


def test_doctor_fix_for_lemonade_not_serving():
    fixes = doctor_fixes(ALL_OK, set(), {"ollama"}, Config(provider="lemonade:m", decider="local"))
    assert len(fixes) == 1
    assert "Lemonade" in fixes[0] and "13305" in fixes[0] and "--provider ollama:" in fixes[0]


def test_lemonade_and_openwebui_are_probed_in_doctor():
    assert {"lemonade", "openwebui"} <= set(cli.LOCAL_SERVERS)


# ---- serve --base-url / --allow-cleartext-base-url (Freefall.app's server address) ----


@pytest.fixture
def clean_env(monkeypatch):
    for name in ("FREEFALL_ALLOW_CLEARTEXT_BASE_URL", "FREEFALL_OPENWEBUI_BASE_URL", "FREEFALL_LEMONADE_BASE_URL"):
        # setenv first: delenv alone records nothing for an unset name, so a
        # value the code under test sets would outlive the test.
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)


def test_serve_base_url_flag_points_the_provider_at_another_computer(clean_env):
    args = cli.build_parser().parse_args(
        [
            "serve",
            "--provider",
            "openwebui:llava",
            "--base-url",
            "openwebui=http://192.168.1.50:3000/api/",
            "--allow-cleartext-base-url",
        ]
    )
    cfg = cli._config_from_args(args)
    assert get_provider(cfg.provider, cfg).base_url == "http://192.168.1.50:3000/api"


def test_serve_base_url_flag_wins_over_the_environment(clean_env, monkeypatch):
    monkeypatch.setenv("FREEFALL_LEMONADE_BASE_URL", "http://127.0.0.1:9/v1")
    cli._apply_base_urls(["lemonade=http://127.0.0.1:13305/v1"])
    assert Config().base_url("lemonade") == "http://127.0.0.1:13305/v1"


def test_serve_base_url_refuses_remote_cleartext_without_the_flag(clean_env):
    with pytest.raises(SystemExit, match="cleartext"):
        cli._apply_base_urls(["openwebui=http://192.168.1.50:3000/api"])


@pytest.mark.parametrize(
    "pair",
    ["openwebui", "=http://127.0.0.1:3000/api", "open webui=http://127.0.0.1:3000/api", "x=", "../x=http://a/"],
)
def test_serve_base_url_needs_vendor_and_url(clean_env, pair):
    with pytest.raises(SystemExit, match="VENDOR=URL"):
        cli._apply_base_urls([pair])


def test_serve_base_url_error_never_echoes_a_credential(clean_env):
    with pytest.raises(SystemExit) as e:
        cli._apply_base_urls(["openwebui=https://me:s3cret-value@laptop.lan/api"])
    assert "s3cret" not in str(e.value)


def test_doctor_maps_the_apps_open_webui_and_lemonade_choices():
    assert cli.APP_PROVIDERS["open webui"] == "openwebui"
    assert cli.APP_PROVIDERS["lemonade"] == "lemonade"


# ---- the brain's allowlist (safety/egress.py): local only on this computer ----


def test_lemonade_and_openwebui_on_this_computer_count_as_local(clean_env, monkeypatch):
    from freefall.safety import egress

    cfg = Config()
    assert egress.is_local("provider", "lemonade:m", cfg)
    assert egress.is_local("provider", "openwebui:m", cfg)
    monkeypatch.setenv("FREEFALL_ALLOW_CLEARTEXT_BASE_URL", "1")
    monkeypatch.setenv("FREEFALL_OPENWEBUI_BASE_URL", "http://192.168.1.50:3000/api")
    assert not egress.is_local("provider", "openwebui:m", cfg)  # another computer: named, not local


def test_local_live_is_local_only_when_its_model_is(clean_env, monkeypatch):
    from freefall.safety import egress

    cfg = Config(provider="openwebui:llava")
    assert egress.is_local("live provider", "local", cfg)
    assert egress.is_local("live provider", "local:lemonade:m", cfg)
    assert not egress.is_local("live provider", "local:openrouter:x/y", cfg)
    assert not egress.is_local("live provider", "local:local", cfg)
    monkeypatch.setenv("FREEFALL_ALLOW_CLEARTEXT_BASE_URL", "1")
    monkeypatch.setenv("FREEFALL_OPENWEBUI_BASE_URL", "http://192.168.1.50:3000/api")
    assert not egress.is_local("live provider", "local", cfg)
