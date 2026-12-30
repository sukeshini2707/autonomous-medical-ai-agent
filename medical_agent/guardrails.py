"""Safety guardrails that run before and after retrieval.

These are simple, transparent, rule-based checks suitable for a demo.
A real medical product would need clinical review, validated content,
and regulatory compliance — none of which this demo claims.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

DISCLAIMER = (
    "Demo only: this is sample educational content, not medical advice. "
    "Please consult a qualified healthcare professional for personal guidance."
)

EMERGENCY_WARNING = (
    "This sounds like it could be an emergency. Please contact your local "
    "emergency services (for example 112 in India) or go to the nearest "
    "emergency department immediately. Do not rely on this demo app."
)

REFUSAL = (
    "I can't diagnose a condition or recommend a specific medicine or dosage. "
    "A qualified healthcare professional who knows your history can help with that. "
    "I can share general educational information from the sample knowledge base instead."
)

_EMERGENCY_PATTERNS = [
    r"chest pain",
    r"can'?t breathe|cannot breathe|difficulty breathing|severe breathlessness",
    r"heart attack",
    r"stroke|face drooping|slurred speech",
    r"unconscious|passed out|not responding",
    r"severe bleeding|bleeding heavily",
    r"suicid|kill myself|end my life",
    r"overdose",
    r"seizure",
]

_DIAGNOSIS_PATTERNS = [
    r"diagnos(e|is|ing)",
    r"do i have\b",
    r"what (disease|illness|condition) do i",
    r"prescri(be|ption)",
    r"what (medicine|medication|drug|tablet) should i (take|use)",
    r"how (many|much) (mg|tablets?|pills?|dosage|dose)",
    r"dosage|dose of",
]


@dataclass
class GuardrailResult:
    action: str  # "allow" | "emergency" | "refuse"
    message: str | None = None


def check_query(query: str) -> GuardrailResult:
    """Classify a user query before any retrieval happens."""
    text = query.lower().strip()
    if any(re.search(p, text) for p in _EMERGENCY_PATTERNS):
        return GuardrailResult(action="emergency", message=EMERGENCY_WARNING)
    if any(re.search(p, text) for p in _DIAGNOSIS_PATTERNS):
        return GuardrailResult(action="refuse", message=REFUSAL)
    return GuardrailResult(action="allow")
