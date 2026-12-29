"""Tests for the llama-cpp-python wheel sourcing and validation helpers in utils.

Covers the switch to upstream (abetlen/llama-cpp-python) release wheels:
  - libc (musl/glibc) detection and wheel-suffix selection
  - upstream wheel URL construction and the libc fallback loop
  - local wheel drop-in support
  - the available-versions listing from the GitHub releases API
  - import validation (including surfacing the real traceback)
"""

import multiprocessing
import json
import os
import sys
from types import SimpleNamespace

import pytest

from homeassistant.components import conversation
from homeassistant.helpers import llm

from custom_components.llama_conversation import utils
from custom_components.llama_conversation.const import (
    EMBEDDED_LLAMA_CPP_PYTHON_VERSION,
    LLAMA_CPP_PYTHON_WHEEL_REPO,
)
from custom_components.llama_conversation.utils import (
    LlamaCppPythonInstallError,
    _load_extension,
    get_available_llama_cpp_versions,
    get_libc,
    get_upstream_wheel_suffixes,
    install_llama_cpp_python,
    validate_llama_cpp_python_installation,
)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_get_libc(monkeypatch):
    cases = [
        (("musl", "1.2.5"), "musl"),
        (("glibc", "2.36"), "glibc"),
        (("GLIBC", "2.36"), "glibc"),
        (("", ""), ""),
        (("weird", "1"), ""),
    ]
    for libc_value, expected in cases:
        monkeypatch.setattr(utils.platform, "libc_ver", lambda: libc_value)
        assert get_libc() == expected

    def raise_libc_ver():
        raise ValueError("unrecognized configuration name")

    monkeypatch.setattr(utils.platform, "libc_ver", raise_libc_ver)
    assert get_libc() == ""


def test_get_upstream_wheel_suffixes(monkeypatch):
    # musl (HAOS / HA container), arm
    monkeypatch.setattr(utils.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(utils.platform, "libc_ver", lambda: ("musl", "1"))
    assert get_upstream_wheel_suffixes() == ["py3-none-musllinux_1_2_aarch64"]

    # glibc, x86_64
    monkeypatch.setattr(utils.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(utils.platform, "libc_ver", lambda: ("glibc", "2.36"))
    assert get_upstream_wheel_suffixes() == [
        "py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64"
    ]

    # unknown libc: both candidates, musl first (HA is musl-based)
    monkeypatch.setattr(utils.platform, "machine", lambda: "amd64")
    monkeypatch.setattr(utils.platform, "libc_ver", lambda: ("", ""))
    assert get_upstream_wheel_suffixes() == [
        "py3-none-musllinux_1_2_x86_64",
        "py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64",
    ]


def _mock_install(monkeypatch, results):
    """Replace _install_package_with_stderr with a recorder.

    ``results`` is a list of (success, error) tuples consumed one per call.
    Returns the list of captured (package, kwargs) pairs.
    """
    calls = []
    state = {"i": 0}

    def fake_install(package, *, upgrade=True, target=None, constraints=None, timeout=None, reinstall=False):
        calls.append((package, {"upgrade": upgrade, "target": target,
                                "constraints": constraints, "timeout": timeout,
                                "reinstall": reinstall}))
        result = results[min(state["i"], len(results) - 1)]
        state["i"] += 1
        return result

    monkeypatch.setattr(utils, "is_installed", lambda _name: False)
    monkeypatch.setattr(utils, "_install_package_with_stderr", fake_install)
    return calls


def test_install_llama_cpp_python_uses_upstream_musl_wheel(monkeypatch):
    monkeypatch.setattr(utils.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(utils.platform, "libc_ver", lambda: ("musl", "1"))
    calls = _mock_install(monkeypatch, [(True, None)])

    assert install_llama_cpp_python("/tmp/fake-config") is True
    assert len(calls) == 1
    expected_url = (
        f"https://github.com/{LLAMA_CPP_PYTHON_WHEEL_REPO}/releases/download/0.3.35"
        f"/llama_cpp_python-{EMBEDDED_LLAMA_CPP_PYTHON_VERSION}-py3-none-musllinux_1_2_aarch64.whl"
    )
    assert calls[0][0] == expected_url
    assert calls[0][1]["reinstall"] is False


def test_install_llama_cpp_python_uses_upstream_glibc_wheel(monkeypatch):
    monkeypatch.setattr(utils.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(utils.platform, "libc_ver", lambda: ("glibc", "2.36"))
    calls = _mock_install(monkeypatch, [(True, None)])

    assert install_llama_cpp_python("/tmp/fake-config") is True
    expected_url = (
        f"https://github.com/{LLAMA_CPP_PYTHON_WHEEL_REPO}/releases/download/0.3.35"
        f"/llama_cpp_python-{EMBEDDED_LLAMA_CPP_PYTHON_VERSION}-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl"
    )
    assert calls[0][0] == expected_url


def test_install_llama_cpp_python_falls_back_to_glibc_wheel_on_unknown_libc(monkeypatch):
    monkeypatch.setattr(utils.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(utils.platform, "libc_ver", lambda: ("", ""))
    calls = _mock_install(monkeypatch, [(False, "musl wheel not supported"), (True, None)])

    assert install_llama_cpp_python("/tmp/fake-config") is True
    assert len(calls) == 2
    assert "musllinux_1_2_x86_64" in calls[0][0]
    assert "manylinux2014_x86_64" in calls[1][0]
    # the second candidate must force a reinstall so uv replaces the first one
    assert calls[0][1]["reinstall"] is False
    assert calls[1][1]["reinstall"] is True


def test_install_llama_cpp_python_specific_version(monkeypatch):
    monkeypatch.setattr(utils.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(utils.platform, "libc_ver", lambda: ("musl", "1"))
    calls = _mock_install(monkeypatch, [(True, None)])

    assert install_llama_cpp_python("/tmp/fake-config", True, "0.3.33") is True
    expected_url = (
        f"https://github.com/{LLAMA_CPP_PYTHON_WHEEL_REPO}/releases/download/v0.3.33"
        "/llama_cpp_python-0.3.33-py3-none-musllinux_1_2_aarch64.whl"
    )
    assert calls[0][0] == expected_url
    assert calls[0][1]["reinstall"] is True


def test_install_llama_cpp_python_specific_forked_version(monkeypatch):
    monkeypatch.setattr(utils.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(utils.platform, "libc_ver", lambda: ("glibc", "2.36"))
    calls = _mock_install(monkeypatch, [(True, None)])

    assert install_llama_cpp_python("/tmp/fake-config", True, "0.3.35+homellm") is True
    expected_url = (
        f"https://github.com/{LLAMA_CPP_PYTHON_WHEEL_REPO}/releases/download/0.3.35"
        "/llama_cpp_python-0.3.35+homellm-py3-none-manylinux2014_aarch64.manylinux_2_17_aarch64.whl"
    )
    assert calls[0][0] == expected_url


def test_install_llama_cpp_python_local_wheel(monkeypatch):
    monkeypatch.setattr(utils.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(utils.platform, "libc_ver", lambda: ("musl", "1"))
    calls = _mock_install(monkeypatch, [(True, None)])

    assert install_llama_cpp_python("/tmp/fake-config", True, "llama_cpp_python-0.3.33-py3-none-musllinux_1_2_aarch64.whl") is True
    assert calls[0][0] == os.path.join(os.path.dirname(utils.__file__), "llama_cpp_python-0.3.33-py3-none-musllinux_1_2_aarch64.whl")


def test_install_llama_cpp_python_raises_on_error(monkeypatch):
    monkeypatch.setattr(utils.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(utils.platform, "libc_ver", lambda: ("musl", "1"))
    _mock_install(monkeypatch, [(False, "boom")])

    with pytest.raises(LlamaCppPythonInstallError, match="boom"):
        install_llama_cpp_python("/tmp/fake-config", raise_on_error=True)


def _release(tag, wheel_names):
    return {
        "tag_name": tag,
        "assets": [{"name": name} for name in wheel_names],
    }


def _mock_releases(monkeypatch, releases, status=200):
    class FakeResponse:
        def __init__(self):
            self.status = status

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def json(self):
            return releases

    class FakeSession:
        def __init__(self):
            self.url = None
            self.params = None

        def get(self, url, **kwargs):
            self.url = url
            self.params = kwargs.get("params")
            return FakeResponse()

    session = FakeSession()
    monkeypatch.setattr(
        utils.aiohttp_client, "async_get_clientsession", lambda _hass: session
    )
    return session


def _musl_aarch64_release_payload():
    return [
        _release("v0.3.35", [
            f"llama_cpp_python-0.3.35-py3-none-musllinux_1_2_aarch64.whl",
            f"llama_cpp_python-0.3.35-py3-none-musllinux_1_2_x86_64.whl",
            f"llama_cpp_python-0.3.35.tar.gz",
        ]),
        # GPU variant releases must be skipped
        _release("v0.3.35-cu124", [
            "llama_cpp_python-0.3.35-py3-none-manylinux_2_35_x86_64.whl",
        ]),
        # older version without a wheel for this platform must be skipped
        _release("v0.3.34", [
            "llama_cpp_python-0.3.34-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl",
        ]),
        _release("v0.3.33", [
            "llama_cpp_python-0.3.33-py3-none-musllinux_1_2_aarch64.whl",
        ]),
        # Local-version fork builds are identified by their artifact version, not
        # by the release tag (which may omit the local identifier).
        _release("0.3.35", [
            "llama_cpp_python-0.3.35+homellm-py3-none-musllinux_1_2_aarch64.whl",
        ]),
    ]


@pytest.mark.asyncio
async def test_get_available_llama_cpp_versions_lists_installable_upstream_releases(monkeypatch, hass):
    monkeypatch.setattr(utils.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(utils.platform, "libc_ver", lambda: ("musl", "1"))
    session = _mock_releases(monkeypatch, _musl_aarch64_release_payload())

    versions = await get_available_llama_cpp_versions(hass)

    assert session.url.startswith(
        f"https://api.github.com/repos/{LLAMA_CPP_PYTHON_WHEEL_REPO}/releases"
    )
    assert session.params == {"per_page": 10, "page": 1}
    remote = [version for version, is_local in versions if not is_local]
    assert remote == ["0.3.35+homellm", "0.3.35", "0.3.33"]


@pytest.mark.asyncio
async def test_get_available_llama_cpp_versions_falls_back_on_error(monkeypatch, hass):
    monkeypatch.setattr(utils.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(utils.platform, "libc_ver", lambda: ("musl", "1"))
    _mock_releases(monkeypatch, None, status=500)

    versions = await get_available_llama_cpp_versions(hass)

    remote = [version for version, is_local in versions if not is_local]
    assert remote == [EMBEDDED_LLAMA_CPP_PYTHON_VERSION]


def test_load_extension_reports_traceback_on_broken_import(monkeypatch, tmp_path):
    (tmp_path / "llama_cpp.py").write_text(
        "raise RuntimeError('llama_cpp import intentionally broken for triage test')\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))

    parent_conn, child_conn = multiprocessing.Pipe()
    _load_extension(child_conn)
    result = parent_conn.recv()

    assert "Traceback" in result
    assert "intentionally broken" in result


def test_load_extension_ok_when_not_installed():
    # llama-cpp-python is not installed in the test environment
    parent_conn, child_conn = multiprocessing.Pipe()
    _load_extension(child_conn)
    assert parent_conn.recv() == "ok"


def _mock_spawn(monkeypatch):
    """Mock process creation while retaining the real pipe handshake."""
    parent_conn, child_conn = multiprocessing.Pipe()
    started_with_config_dir = []

    class FakeProcess:
        exitcode = None

        def __init__(self, *, target, args):
            assert target is _load_extension
            self.child_conn = args[0]

        def start(self):
            started_with_config_dir.append(utils._get_config_dir() in sys.path)
            self.child_conn.send("ok")
            self.exitcode = 0

        def join(self):
            pass

    class FakeContext:
        @staticmethod
        def Pipe():
            return parent_conn, child_conn

        @staticmethod
        def Process(*, target, args):
            return FakeProcess(target=target, args=args)

    monkeypatch.setattr(utils.multiprocessing, "get_context", lambda _method: FakeContext())
    return started_with_config_dir


def test_validate_llama_cpp_python_installation_spawns_and_passes(monkeypatch):
    started_with_config_dir = _mock_spawn(monkeypatch)

    validate_llama_cpp_python_installation()

    assert started_with_config_dir == [True]


@pytest.mark.asyncio
async def test_validate_llama_cpp_python_installation_config_dir_not_on_sys_path(monkeypatch):
    # HA >= 2026.9 launches python with -P (home-assistant/core#180967): the
    # config dir is no longer on the parent's sys.path, and a spawned child
    # inherits exactly that path with a fresh sys.modules. The config dir must
    # be mounted in time for start() to snapshot it into the child, or the
    # child dies with ModuleNotFoundError: No module named 'custom_components'
    # and the validation fails with a bare exit code.
    while REPO_ROOT in sys.path:
        sys.path.remove(REPO_ROOT)
    started_with_config_dir = _mock_spawn(monkeypatch)
    try:
        validate_llama_cpp_python_installation()
        assert started_with_config_dir == [True]
        # the function must not leave the config dir mounted
        assert REPO_ROOT not in sys.path
    finally:
        if REPO_ROOT not in sys.path:
            sys.path.insert(0, REPO_ROOT)

class _PrefixTool(llm.Tool):
    def __init__(self, name: str, result: str) -> None:
        self.name = name
        self.result = result
        self.calls: list[llm.ToolInput] = []

    async def async_call(self, hass, tool_input, llm_context):
        self.calls.append(tool_input)
        return llm.ToolResult(data={"result": self.result})


def _prefix_instance(hass, tools: list[llm.Tool]) -> llm.APIInstance:
    return llm.APIInstance(
        api=SimpleNamespace(hass=hass, id="test", name="Test"),
        api_prompt="Call intent__HassTurnOn and other__HassGetState",
        llm_context=None,
        tools=tools,
    )


@pytest.mark.asyncio
async def test_strip_tool_name_prefixes_keeps_first_duplicate_and_logs(hass, caplog):
    first = _PrefixTool("intent__HassTurnOn", "first")
    second = _PrefixTool("other__HassTurnOn", "second")
    other = _PrefixTool("other__HassGetState", "other")
    instance = _prefix_instance(hass, [first, second, other])

    normalized = utils.strip_tool_name_prefixes(instance)

    assert [tool.name for tool in normalized.tools] == ["HassTurnOn", "HassGetState"]
    assert normalized.api_prompt == "Call HassTurnOn and HassGetState"
    assert "duplicate tools were removed" in caplog.text
    assert "other__HassTurnOn" in caplog.text

    result = await normalized.async_call_tool(llm.ToolInput("HassTurnOn", {}))

    assert result.data == {"result": "first"}
    assert first.calls[0].tool_name == "intent__HassTurnOn"
    assert second.calls == []


def test_get_oai_formatted_messages_serializes_tool_results():
    # Home Assistant 2026.10 changed ToolResultContent.result from a plain dict to an
    # llm.ToolResult, and the deprecated tool_result property raises AttributeError when
    # serializing a plain dict (issue #412). The chat log shape, the wrapped-error shape
    # produced by MalformedToolCallException, and the correction messages themselves must
    # all serialize without touching the deprecated property.
    from custom_components.llama_conversation.utils import (
        MalformedToolCallException,
        get_oai_formatted_messages,
        wrap_tool_result,
        tool_result_data,
    )

    chat_log_style = conversation.ToolResultContent("agent", "id1", "test_tool", llm.ToolResult(data={"answer": 42}))
    wrapped_error_style = conversation.ToolResultContent("agent", "id2", "test_tool", wrap_tool_result({"answer": 7}))
    assert tool_result_data(chat_log_style) == {"answer": 42}
    assert tool_result_data(wrapped_error_style) == {"answer": 7}

    for content in (chat_log_style, wrapped_error_style):
        expected = tool_result_data(content)
        as_string = get_oai_formatted_messages([content], tool_result_to_str=True)
        assert as_string[0]["role"] == "tool"
        assert json.loads(as_string[0]["content"]) == expected

        as_structured = get_oai_formatted_messages([content], tool_result_to_str=False)
        assert as_structured[0]["content"][0]["response"]["result"] == expected

    correction = MalformedToolCallException("agent", "id3", "unknown", "{bad", "bad json").as_tool_messages()
    messages = get_oai_formatted_messages(list(correction), tool_result_to_str=True)
    assert json.loads(messages[-1]["content"])["error"].startswith("Error occurred calling tool")

def test_pip_install_kwargs_across_home_assistant_versions(monkeypatch):
    # Home Assistant 2026.11 dropped the config_dir parameter from pip_kwargs when it
    # stopped installing dependencies into the config dir (issue #419). The parameter
    # must be detected from the signature instead of comparing version numbers.
    from custom_components.llama_conversation.utils import pip_install_kwargs

    def old_pip_kwargs(config_dir):
        return {"target": os.path.join(config_dir, "deps"), "timeout": 60}

    def new_pip_kwargs():
        return {"timeout": 60}

    monkeypatch.setattr(utils, "pip_kwargs", old_pip_kwargs)
    assert pip_install_kwargs("/config") == {"target": "/config/deps", "timeout": 60}

    monkeypatch.setattr(utils, "pip_kwargs", new_pip_kwargs)
    assert pip_install_kwargs("/config") == {"timeout": 60}


def test_parse_extra_headers_accepts_all_input_shapes():
    from custom_components.llama_conversation.utils import parse_extra_headers

    # dict passthrough
    assert parse_extra_headers({"X-A": "1"}) == {"X-A": "1"}
    # object selector key/value entries
    assert parse_extra_headers([{"key": "X-A", "value": "1"}, {"key": "X-B", "value": "2"}]) == {"X-A": "1", "X-B": "2"}
    # JSON object string (legacy)
    assert parse_extra_headers('{"X-A": "1"}') == {"X-A": "1"}
    # header lines (legacy)
    assert parse_extra_headers("X-A: 1\nX-B=2") == {"X-A": "1", "X-B": "2"}
    # empty inputs
    assert parse_extra_headers(None) == {}
    assert parse_extra_headers("") == {}
    assert parse_extra_headers([]) == {}

    with pytest.raises(ValueError):
        parse_extra_headers([{"key": "", "value": "1"}])
    with pytest.raises(ValueError):
        parse_extra_headers({"X-A": 1})
    with pytest.raises(ValueError):
        parse_extra_headers("no separator here")


def test_parse_extra_body_accepts_all_input_shapes():
    from custom_components.llama_conversation.utils import parse_extra_body

    # object selector entries with JSON string values coerced
    assert parse_extra_body([{"key": "n", "value": "3"}, {"key": "flag", "value": "false"}]) == {"n": 3, "flag": False}
    # dict with string values coerced
    assert parse_extra_body({"list": "[1, 2]", "text": "hello"}) == {"list": [1, 2], "text": "hello"}
    # JSON object string (legacy)
    assert parse_extra_body('{"n": 3}') == {"n": 3}
    # empty inputs
    assert parse_extra_body(None) == {}
    assert parse_extra_body("") == {}
    assert parse_extra_body([]) == {}

    with pytest.raises(ValueError):
        parse_extra_body([{"key": "", "value": "1"}])
    with pytest.raises(ValueError):
        parse_extra_body("[1, 2]")
    with pytest.raises(ValueError):
        parse_extra_body("not json")


def test_get_oai_formatted_messages_keeps_plain_assistant_replies():
    # Earlier answers without tool calls must stay in the history, otherwise the model sees
    # unanswered questions and answers them again (issue #384).
    from custom_components.llama_conversation.utils import get_oai_formatted_messages

    messages = get_oai_formatted_messages([
        conversation.UserContent("What is the capital of Finland?"),
        conversation.AssistantContent("agent", "Helsinki."),
        conversation.UserContent("Play lo-fi."),
    ])

    assert [m["role"] for m in messages] == ["user", "assistant", "user"]
    assert messages[1]["content"] == "Helsinki."
