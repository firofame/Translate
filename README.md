# Malayalam translation

Async helper that translates text to Malayalam with Gemini. Requires Python 3.11+
(`google-genai` 2.x) and [uv](https://docs.astral.sh/uv/).

```sh
uv sync
export GEMINI_GATEWAY_URL=... GEMINI_GATEWAY_TOKEN=...   # preferred (rotates keys)
# or: export GEMINI_API_KEY=...   # or GOOGLE_API_KEY
uv run python app.py "Peace be upon you."
echo "Long transcript..." | uv run python app.py --prompt translate_khutbah
```

From Python:

```python
from app import convert_to_malayalam, TranslationError

text = await convert_to_malayalam("Peace be upon you.")
text = await convert_to_malayalam(transcript, prompt="translate_khutbah")
```

- Prompts live in `prompts/<name>.txt` (`translate` is the default).
- The Gemini client is created lazily on first call, so importing never fails.
- Transient errors (5xx, 429, timeouts) are retried twice with backoff.
- Empty input raises `ValueError`; API failures, empty responses and translations cut short raise
  `TranslationError` (a `RuntimeError` subclass, so old `except RuntimeError` still works).
- Override the models with `GEMINI_TRANSLATE_MODEL` (default `gemini-helium`) and `GEMINI_TRANSLATE_FALLBACK_MODEL` (default `gemini-flash-lite-latest`).

## Development

```sh
uv sync
uv run ruff check . && uv run ruff format --check .
uv run pytest
```

Tests mock the Gemini client and make no network calls.
