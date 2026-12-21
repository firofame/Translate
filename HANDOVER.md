# Handover

Async Python helper translating text to Malayalam with Gemini (uv project).

## Decisions (why)

- Default model `gemini-flash-lite-latest`: cheapest text model, per the global Gemini rule.
- Prompts live in `prompts/` and are validated, so a typo fails fast instead of sending a bad prompt.

## Rejected options

- None recorded yet. Add them here as they come up.
