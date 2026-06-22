"""Talk to a Large Language Model (LLM) — here, Anthropic's Claude.

This is deliberately **key-optional**: if an ``ANTHROPIC_API_KEY`` is available the
functions call the real Claude API; if not, they return a clear *templated* answer
assembled from the retrieved context. That way the notebooks run end-to-end for
free, and "light up" with real generation the moment a key is added.

LLM = Large Language Model: an AI trained to read and write text (Claude, GPT, etc.).
"""
from __future__ import annotations

import os

# A current, low-cost Claude model. Change if you prefer a larger one.
DEFAULT_MODEL = "claude-haiku-4-5-20251001"


def has_api_key() -> bool:
    """True if an Anthropic API key is set in the environment."""
    return bool(os.environ.get("ANTHROPIC_API_KEY"))


def _template_answer(query: str, contexts: list[str]) -> str:
    """Offline fallback: a tidy answer built straight from retrieved context."""
    joined = "\n\n".join(f"- {c.strip()}" for c in contexts)
    return (
        "[note] No ANTHROPIC_API_KEY set — showing a templated answer built from the "
        "retrieved documents. Add a key for a fluent LLM-written response.\n\n"
        f"QUESTION:\n{query}\n\n"
        f"MOST RELEVANT KNOWLEDGE RETRIEVED:\n{joined}\n\n"
        "SUGGESTED ACTION: follow the recommended action(s) in the retrieved "
        "passages above, prioritising the highest-severity matching failure mode."
    )


def generate_answer(query: str, contexts: list[str], model: str = DEFAULT_MODEL,
                    system: str | None = None) -> str:
    """Answer ``query`` grounded in ``contexts`` (retrieved passages).

    Falls back to a template if there's no API key or the call fails.
    """
    if not has_api_key():
        return _template_answer(query, contexts)

    try:
        import anthropic

        client = anthropic.Anthropic()
        context_block = "\n\n---\n\n".join(contexts)
        system = system or (
            "You are a maintenance engineering assistant. Using ONLY the provided "
            "context, write a concise maintenance recommendation / work-order. Cite "
            "the relevant failure-mode IDs (e.g. FM-01) when present. If the context "
            "is insufficient, say so — do not invent procedures."
        )
        msg = client.messages.create(
            model=model,
            max_tokens=600,
            system=system,
            messages=[{
                "role": "user",
                "content": f"CONTEXT:\n{context_block}\n\nQUESTION:\n{query}",
            }],
        )
        return msg.content[0].text
    except Exception as exc:  # network / auth / model-id issues -> graceful fallback
        return (f"[warning] LLM call failed ({exc}); showing templated answer instead.\n\n"
                + _template_answer(query, contexts))
