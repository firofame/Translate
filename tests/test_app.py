"""Tests for app.py. The Gemini client is always mocked; no network calls."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from google.genai import errors

import app


def make_client(*results):
    """Fake genai.Client whose aio.models.generate_content yields results in order."""
    client = MagicMock()
    side_effect = [
        r if isinstance(r, Exception) else SimpleNamespace(text=r, candidates=[]) for r in results
    ]
    client.aio.models.generate_content = AsyncMock(side_effect=side_effect)
    return client


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    sleep = AsyncMock()
    monkeypatch.setattr(app.asyncio, "sleep", sleep)
    return sleep


@pytest.fixture(autouse=True)
def reset_client(monkeypatch):
    monkeypatch.setattr(app, "_client", None)
    app._clients_by_loop.clear()
    yield
    app._clients_by_loop.clear()


async def test_translate_success_strips_and_sends_prompt():
    client = make_client("  സമാധാനം  \n")
    assert await app.convert_to_malayalam("Peace", client=client) == "സമാധാനം"
    kwargs = client.aio.models.generate_content.await_args.kwargs
    assert kwargs["model"] == app.MODEL
    assert kwargs["contents"] == "Input Text to Convert:\n\nPeace"
    assert kwargs["config"].system_instruction == app.SYSTEM_PROMPT
    assert kwargs["config"].thinking_config == app.CONFIG.thinking_config


async def test_translate_khutbah_prompt():
    client = make_client("ഖുത്ബ")
    await app.convert_to_malayalam("text", prompt="translate_khutbah", client=client)
    kwargs = client.aio.models.generate_content.await_args.kwargs
    system_instruction = kwargs["config"].system_instruction
    assert system_instruction == app.load_prompt("translate_khutbah")
    assert system_instruction != app.SYSTEM_PROMPT


@pytest.mark.parametrize("text", ["", "   \n\t"])
async def test_empty_input_rejected(text):
    client = make_client("x")
    with pytest.raises(ValueError):
        await app.convert_to_malayalam(text, client=client)
    client.aio.models.generate_content.assert_not_awaited()


async def test_negative_max_retries_rejected():
    client = make_client("x")
    with pytest.raises(ValueError, match="max_retries"):
        await app.convert_to_malayalam("text", client=client, max_retries=-1)
    client.aio.models.generate_content.assert_not_awaited()


async def test_non_string_rejected():
    with pytest.raises(TypeError):
        await app.convert_to_malayalam(None, client=make_client("x"))


@pytest.mark.parametrize("bad", ["nope", "../secret", "a/b", ".hidden", ""])
async def test_unknown_or_unsafe_prompt(bad):
    with pytest.raises(ValueError):
        await app.convert_to_malayalam("hi", prompt=bad, client=make_client("x"))


@pytest.mark.parametrize("empty", [None, "", "   "])
async def test_empty_response_raises(empty):
    with pytest.raises(app.TranslationError, match="empty response"):
        await app.convert_to_malayalam("hi", client=make_client(empty))


async def test_empty_response_reports_finish_reason():
    client = MagicMock()
    reason = SimpleNamespace(name="SAFETY")
    response = SimpleNamespace(text=None, candidates=[SimpleNamespace(finish_reason=reason)])
    client.aio.models.generate_content = AsyncMock(return_value=response)
    with pytest.raises(app.TranslationError, match="SAFETY"):
        await app.convert_to_malayalam("hi", client=client)


@pytest.mark.parametrize("name", ["MAX_TOKENS", "SAFETY", "RECITATION"])
async def test_cut_off_translation_raises(name):
    client = MagicMock()
    candidate = SimpleNamespace(finish_reason=SimpleNamespace(name=name))
    client.aio.models.generate_content = AsyncMock(
        return_value=SimpleNamespace(text="പകുതി", candidates=[candidate])
    )
    with pytest.raises(app.TranslationError, match=f"incomplete.*{name}"):
        await app.convert_to_malayalam("hi", client=client)


async def test_finished_translation_is_returned():
    client = MagicMock()
    candidate = SimpleNamespace(finish_reason=SimpleNamespace(name="STOP"))
    client.aio.models.generate_content = AsyncMock(
        return_value=SimpleNamespace(text="മുഴുവൻ", candidates=[candidate])
    )
    assert await app.convert_to_malayalam("hi", client=client) == "മുഴുവൻ"


def test_translation_error_is_runtime_error():
    # Callers that caught RuntimeError keep working.
    assert issubclass(app.TranslationError, RuntimeError)


@pytest.mark.parametrize(
    "exc",
    [
        errors.ServerError(503, {"error": {"message": "overloaded"}}),
        errors.ClientError(429, {"error": {"message": "rate limited"}}),
        httpx.ReadTimeout("timeout"),
        TimeoutError(),
    ],
)
async def test_transient_errors_are_retried(exc, no_sleep, monkeypatch):
    monkeypatch.setattr(app, "FALLBACK_MODEL", "")
    client = make_client(exc, "ശരി")
    assert await app.convert_to_malayalam("ok", client=client) == "ശരി"
    assert client.aio.models.generate_content.await_count == 2
    no_sleep.assert_awaited_once_with(app.RETRY_BASE_DELAY)


async def test_retries_exhausted(no_sleep, monkeypatch):
    monkeypatch.setattr(app, "FALLBACK_MODEL", "")
    err = errors.ServerError(500, {"error": {"message": "boom"}})
    client = make_client(err, err, err)
    with pytest.raises(app.TranslationError) as info:
        await app.convert_to_malayalam("ok", client=client, max_retries=2)
    assert info.value.__cause__ is err
    assert client.aio.models.generate_content.await_count == 3
    assert [c.args[0] for c in no_sleep.await_args_list] == [2.0, 4.0]


async def test_primary_retryable_falls_back_to_fallback_model(no_sleep, monkeypatch):
    monkeypatch.setattr(app, "MODEL", "gemini-helium")
    monkeypatch.setattr(app, "FALLBACK_MODEL", "gemini-flash-lite-latest")
    err = errors.ClientError(429, {"error": {"message": "quota"}})
    client = make_client(err, "ശരി")
    assert await app.convert_to_malayalam("ok", client=client) == "ശരി"
    models_called = [c.kwargs["model"] for c in client.aio.models.generate_content.await_args_list]
    assert models_called == ["gemini-helium", "gemini-flash-lite-latest"]
    no_sleep.assert_not_awaited()


@pytest.mark.parametrize(
    "exc",
    [errors.ClientError(400, {"error": {"message": "bad request"}}), KeyError("x")],
)
async def test_non_retryable_errors_fail_fast(exc, no_sleep):
    client = make_client(exc, "unused")
    with pytest.raises(app.TranslationError):
        await app.convert_to_malayalam("ok", client=client)
    assert client.aio.models.generate_content.await_count == 1
    no_sleep.assert_not_awaited()


def test_get_client_requires_api_key(monkeypatch):
    monkeypatch.delenv("GEMINI_GATEWAY_URL", raising=False)
    monkeypatch.delenv("GEMINI_GATEWAY_TOKEN", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(app.TranslationError, match="GEMINI_GATEWAY_URL.*API_KEY"):
        app.get_client()


def test_get_client_is_lazy_and_cached(monkeypatch):
    monkeypatch.delenv("GEMINI_GATEWAY_URL", raising=False)
    monkeypatch.delenv("GEMINI_GATEWAY_TOKEN", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    created = []
    monkeypatch.setattr(app.genai, "Client", lambda **kw: created.append(kw) or object())
    assert app.get_client() is app.get_client()
    assert created == [{"http_options": {"timeout": app.TIMEOUT_MS}}]


def test_get_client_prefers_gateway(monkeypatch):
    monkeypatch.setenv("GEMINI_GATEWAY_URL", "https://gateway.example/")
    monkeypatch.setenv("GEMINI_GATEWAY_TOKEN", "gw-tok")
    monkeypatch.setenv("GEMINI_API_KEY", "direct-key")
    created = []
    monkeypatch.setattr(app.genai, "Client", lambda **kw: created.append(kw) or object())
    assert app.get_client() is app.get_client()
    assert created == [
        {
            "api_key": "gw-tok",
            "http_options": {
                "base_url": "https://gateway.example",
                "timeout": app.TIMEOUT_MS,
            },
        }
    ]


@pytest.mark.parametrize(
    ("url", "token"),
    [("https://gateway.example", ""), ("", "gw-tok")],
)
def test_get_client_rejects_partial_gateway_config(monkeypatch, url, token):
    monkeypatch.setenv("GEMINI_GATEWAY_URL", url)
    monkeypatch.setenv("GEMINI_GATEWAY_TOKEN", token)
    with pytest.raises(
        app.TranslationError,
        match="Both GEMINI_GATEWAY_URL and GEMINI_GATEWAY_TOKEN",
    ):
        app.get_client()


async def test_uses_default_client(monkeypatch):
    client = make_client("ok")
    monkeypatch.setattr(app, "get_client", lambda: client)
    assert await app.convert_to_malayalam("hi") == "ok"


def test_available_prompts():
    assert {"translate", "translate_khutbah"} <= set(app.available_prompts())


def test_main_with_args(monkeypatch, capsys):
    monkeypatch.setattr(app, "get_client", lambda: make_client("മലയാളം"))
    assert app.main(["Hello", "world"]) == 0
    assert capsys.readouterr().out.strip() == "മലയാളം"


def test_main_reads_stdin(monkeypatch, capsys):
    client = make_client("ok")
    monkeypatch.setattr(app, "get_client", lambda: client)
    monkeypatch.setattr(app.sys, "stdin", SimpleNamespace(read=lambda: "from stdin"))
    assert app.main(["-p", "translate_khutbah"]) == 0
    contents = client.aio.models.generate_content.await_args.kwargs["contents"]
    assert contents.endswith("from stdin")


def test_main_reports_errors(monkeypatch, capsys):
    monkeypatch.setattr(app, "get_client", lambda: make_client(None))
    assert app.main(["hi"]) == 1
    assert "error:" in capsys.readouterr().err


def test_main_stdin_decode_error_is_reported_not_raised(monkeypatch, capsys):
    def bad_read():
        raise UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid start byte")

    monkeypatch.setattr(app.sys, "stdin", SimpleNamespace(read=bad_read))
    assert app.main([]) == 1
    assert "error:" in capsys.readouterr().err


def test_main_empty_stdin(monkeypatch, capsys):
    client = make_client("unused")
    monkeypatch.setattr(app, "get_client", lambda: client)
    monkeypatch.setattr(app.sys, "stdin", SimpleNamespace(read=lambda: "  \n"))
    assert app.main([]) == 1
    assert "error: text is empty" in capsys.readouterr().err
    client.aio.models.generate_content.assert_not_awaited()


@pytest.mark.parametrize("bad", ["translate\x00", "translate/x", "..\\secret"])
def test_prompt_name_with_nul_or_separator_rejected(bad):
    with pytest.raises(ValueError, match="Invalid prompt name"):
        app.load_prompt(bad)


async def test_empty_response_without_candidates():
    client = MagicMock()
    client.aio.models.generate_content = AsyncMock(
        return_value=SimpleNamespace(text=None, candidates=None)
    )
    with pytest.raises(app.TranslationError, match="empty response"):
        await app.convert_to_malayalam("hi", client=client)


async def test_client_error_408_is_retried(no_sleep, monkeypatch):
    monkeypatch.setattr(app, "FALLBACK_MODEL", "")
    err = errors.ClientError(408, {"error": {"message": "request timeout"}})
    client = make_client(err, "ശരി")
    assert await app.convert_to_malayalam("ok", client=client) == "ശരി"
    assert client.aio.models.generate_content.await_count == 2


async def test_client_error_404_fails_fast(no_sleep):
    err = errors.ClientError(404, {"error": {"message": "not found"}})
    client = make_client(err, "unused")
    with pytest.raises(app.TranslationError):
        await app.convert_to_malayalam("ok", client=client)
    assert client.aio.models.generate_content.await_count == 1
    no_sleep.assert_not_awaited()


async def test_no_retries_when_max_retries_zero(no_sleep):
    err = errors.ServerError(503, {"error": {"message": "overloaded"}})
    client = make_client(err, "unused")
    with pytest.raises(app.TranslationError):
        await app.convert_to_malayalam("ok", client=client, max_retries=0)
    assert client.aio.models.generate_content.await_count == 1
    no_sleep.assert_not_awaited()


def test_get_client_accepts_google_api_key(monkeypatch):
    monkeypatch.delenv("GEMINI_GATEWAY_URL", raising=False)
    monkeypatch.delenv("GEMINI_GATEWAY_TOKEN", raising=False)
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    created = []
    monkeypatch.setattr(app.genai, "Client", lambda **kw: created.append(kw) or object())
    assert app.get_client() is not None
    assert created == [{"http_options": {"timeout": app.TIMEOUT_MS}}]


def test_get_client_is_cached_per_event_loop(monkeypatch):
    monkeypatch.delenv("GEMINI_GATEWAY_URL", raising=False)
    monkeypatch.delenv("GEMINI_GATEWAY_TOKEN", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    created = []
    monkeypatch.setattr(
        app.genai, "Client", lambda **kw: (c := object()) and (created.append(c) or c)
    )

    async def get_twice():
        return app.get_client(), app.get_client()

    first_a, first_b = asyncio.run(get_twice())
    second_a, second_b = asyncio.run(get_twice())
    assert first_a is first_b
    assert second_a is second_b
    assert first_a is not second_a
    assert len(created) == 2
