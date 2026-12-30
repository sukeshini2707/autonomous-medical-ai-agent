"""Optional LLM integration point (not required to run the demo).

The original project concept used an LLM (Gemini) with LangChain /
LlamaIndex-style orchestration to phrase grounded answers. This rebuilt
demo keeps that step optional and clearly separated:

- Default: extractive answers built only from retrieved passages.
  No API key, no network call, fully reproducible.
- Optional: set GEMINI_API_KEY in your environment and implement
  `generate_grounded_answer` with the Gemini API or a LangChain chain,
  passing ONLY the retrieved passages as context and instructing the
  model to cite them and refuse when context is insufficient.

Never commit an API key to git. Use environment variables or a local
`.env` file (already covered by .gitignore).
"""

from __future__ import annotations

import os


def llm_configured() -> bool:
    return bool(os.environ.get("GEMINI_API_KEY"))


def generate_grounded_answer(question: str, passages: list[str]) -> str:
    raise NotImplementedError(
        "LLM generation is an optional stub in this demo. "
        "Implement it with Gemini/LangChain using only the retrieved "
        "passages as grounding context, or use the default extractive answer."
    )
