"""Translate Telegram message text to Malayalam."""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import sys
import weakref
from functools import lru_cache
from pathlib import Path

import httpx
from google import genai
from google.genai import errors, types

logger = logging.getLogger("bot.translate")

PROMPTS_DIR = Path(__file__).parent / "prompts"
DEFAULT_PROMPT = "translate"
MODEL = os.getenv("GEMINI_TRANSLATE_MODEL", "gemini-helium")
FALLBACK_MODEL = os.getenv("GEMINI_TRANSLATE_FALLBACK_MODEL", "gemini-flash-lite-latest")
TIMEOUT_MS = 120_000
MAX_RETRIES = 2
RETRY_BASE_DELAY = 2.0
RETRYABLE_CLIENT_CODES = {408, 429}

CONFIG = types.GenerateContentConfig(
    thinking_config=types.ThinkingConfig(thinking_level=types.ThinkingLevel.MEDIUM),
)


class TranslationError(RuntimeError):
    """Raised when a translation cannot be produced."""


@lru_cache
def load_prompt(name: str = DEFAULT_PROMPT) -> str:
    """Load a system prompt from prompts/<name>.txt."""
    if not name or "/" in name or "\\" in name or "\x00" in name or name.startswith("."):
        raise ValueError(f"Invalid prompt name: {name!r}")
    path = PROMPTS_DIR / f"{name}.txt"
    try:
        text = path.read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        available = ", ".join(available_prompts()) or "none"
        raise ValueError(f"Unknown prompt {name!r} (available: {available})") from None
    if not text:
        raise ValueError(f"Prompt file is empty: {path}")
    return text


def available_prompts() -> list[str]:
    return sorted(p.stem for p in PROMPTS_DIR.glob("*.txt"))


# Kept for backwards compatibility with code importing SYSTEM_PROMPT.
SYSTEM_PROMPT = load_prompt(DEFAULT_PROMPT)

_client: genai.Client | None = None
_clients_by_loop: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, genai.Client] = (
    weakref.WeakKeyDictionary()
)


def _build_client() -> genai.Client:
    gateway_url = os.getenv("GEMINI_GATEWAY_URL", "").strip().rstrip("/")
    gateway_token = os.getenv("GEMINI_GATEWAY_TOKEN", "").strip()
    if gateway_url and gateway_token:
        return genai.Client(
            api_key=gateway_token,
            http_options={"base_url": gateway_url, "timeout": TIMEOUT_MS},
        )
    if gateway_url or gateway_token:
        raise TranslationError(
            "Both GEMINI_GATEWAY_URL and GEMINI_GATEWAY_TOKEN must be set to use the gateway"
        )
    if os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY"):
        return genai.Client(http_options={"timeout": TIMEOUT_MS})
    raise TranslationError(
        "Set GEMINI_GATEWAY_URL + GEMINI_GATEWAY_TOKEN, or GOOGLE_API_KEY / GEMINI_API_KEY"
    )


def get_client() -> genai.Client:
    """Create the Gemini client lazily, cached per running event loop."""
    global _client
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        if _client is None:
            _client = _build_client()
        return _client
    client = _clients_by_loop.get(loop)
    if client is None:
        client = _build_client()
        _clients_by_loop[loop] = client
    return client


def _is_retryable(exc: Exception) -> bool:
    if isinstance(exc, errors.ServerError):
        return True
    if isinstance(exc, errors.ClientError):
        return exc.code in RETRYABLE_CLIENT_CODES
    return isinstance(exc, (TimeoutError, ConnectionError, httpx.TransportError))


async def convert_to_malayalam(
    text: str,
    *,
    prompt: str = DEFAULT_PROMPT,
    client: genai.Client | None = None,
    max_retries: int = MAX_RETRIES,
) -> str:
    """Translate plain text to Malayalam.

    ``prompt`` selects a file in prompts/ (e.g. "translate", "translate_khutbah").
    Transient errors (5xx, 429, timeouts) are retried with exponential backoff.

    Returns the translated Malayalam text.
    Raises ValueError for invalid input, TranslationError (a RuntimeError) on failure.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be str, not {type(text).__name__}")
    if not text.strip():
        raise ValueError("text is empty")
    if max_retries < 0:
        raise ValueError(f"max_retries must be >= 0, not {max_retries}")

    system_prompt = load_prompt(prompt)
    client = client or get_client()
    contents = f"Input Text to Convert:\n\n{text}"
    config = types.GenerateContentConfig(
        system_instruction=system_prompt,
        thinking_config=CONFIG.thinking_config,
    )

    models = [MODEL]
    if FALLBACK_MODEL and FALLBACK_MODEL != MODEL and max_retries > 0:
        models.append(FALLBACK_MODEL)

    logger.info("Translating text: text_len=%d prompt=%s model=%s", len(text), prompt, MODEL)
    response = None
    for idx, model in enumerate(models):
        is_fallback_available = idx < len(models) - 1
        attempts = 1 if is_fallback_available else max_retries + 1
        for attempt in range(attempts):
            try:
                response = await client.aio.models.generate_content(
                    model=model, contents=contents, config=config
                )
                break
            except Exception as e:
                if _is_retryable(e):
                    if attempt < attempts - 1:
                        delay = RETRY_BASE_DELAY * 2**attempt
                        logger.warning(
                            "Gemini call failed (%s, model=%s), retry %d/%d in %.0fs",
                            e,
                            model,
                            attempt + 1,
                            attempts - 1,
                            delay,
                        )
                        await asyncio.sleep(delay)
                        continue
                    if is_fallback_available:
                        logger.warning(
                            "Gemini primary %s failed (%s); falling back to %s",
                            model,
                            e,
                            models[idx + 1],
                        )
                        break
                logger.error("Gemini call failed (model=%s): %s", model, e)
                raise TranslationError(f"Gemini request failed: {e}") from e
        if response is not None:
            break

    result = (response.text or "").strip()
    reason = _finish_reason(response)
    if not result:
        logger.error("Gemini returned empty response (finish_reason=%s)", reason)
        raise TranslationError(f"Gemini returned empty response (finish_reason={reason})")

    # Text that stopped early (e.g. MAX_TOKENS) looks complete but misses its end.
    if reason not in (None, "STOP", "FINISH_REASON_UNSPECIFIED"):
        logger.error("Gemini stopped early (finish_reason=%s)", reason)
        raise TranslationError(f"translation is incomplete (finish_reason={reason})")

    logger.info("Translated text length: %d", len(result))
    return result


def _finish_reason(response) -> str | None:
    try:
        reason = response.candidates[0].finish_reason
    except (AttributeError, IndexError, TypeError):
        return None
    return getattr(reason, "name", None) or (str(reason) if reason else None)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Translate text to Malayalam with Gemini.")
    parser.add_argument("text", nargs="*", help="text to translate (default: read stdin)")
    parser.add_argument(
        "-p", "--prompt", default=DEFAULT_PROMPT, help=f"prompt name in prompts/ ({DEFAULT_PROMPT})"
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING)

    try:
        # Reading stdin can fail with UnicodeDecodeError (a ValueError) on
        # non-UTF-8 input; keep it inside the try so it is reported, not raised.
        text = " ".join(args.text) if args.text else sys.stdin.read()
        print(asyncio.run(convert_to_malayalam(text, prompt=args.prompt)))
    except (ValueError, TranslationError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
