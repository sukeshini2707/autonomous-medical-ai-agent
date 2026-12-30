"""Agent orchestration: guardrails -> retrieval -> grounded answer."""

from __future__ import annotations

from dataclasses import dataclass, field

from .guardrails import DISCLAIMER, check_query
from .knowledge_base import load_knowledge_base
from .retrieval import TfidfRetriever

# Below this cosine score we treat retrieval as "no relevant sample content"
# rather than guessing. Tuned for the tiny sample knowledge base.
MIN_RELEVANCE_SCORE = 0.05


@dataclass
class AgentResponse:
    answer: str
    action: str  # "answered" | "emergency" | "refused" | "no_match"
    sources: list[dict] = field(default_factory=list)
    disclaimer: str = DISCLAIMER

    def to_dict(self) -> dict:
        return {
            "answer": self.answer,
            "action": self.action,
            "sources": self.sources,
            "disclaimer": self.disclaimer,
        }


class MedicalInfoAgent:
    """Answers general questions from a sample knowledge base only."""

    def __init__(self, retriever: TfidfRetriever | None = None) -> None:
        self.retriever = retriever or TfidfRetriever(load_knowledge_base())

    def answer(self, question: str) -> AgentResponse:
        question = (question or "").strip()
        if not question:
            return AgentResponse(
                answer="Please ask a general health-information question.",
                action="no_match",
            )

        guardrail = check_query(question)
        if guardrail.action == "emergency":
            return AgentResponse(answer=guardrail.message or "", action="emergency")
        if guardrail.action == "refuse":
            return AgentResponse(answer=guardrail.message or "", action="refused")

        passages = [
            p for p in self.retriever.retrieve(question, top_k=3)
            if p.score >= MIN_RELEVANCE_SCORE
        ]
        if not passages:
            return AgentResponse(
                answer=(
                    "I don't have relevant information in the sample knowledge "
                    "base for that question, so I won't guess. Try asking about "
                    "hydration, hand hygiene, sleep, activity, or balanced meals."
                ),
                action="no_match",
            )

        # Extractive, grounded answer: only text from retrieved passages,
        # each with a citation back to its sample source.
        lines = ["Based on the sample knowledge base:"]
        sources = []
        for passage in passages:
            doc = passage.document
            lines.append(f"- {doc.text} [{doc.id}]")
            sources.append(
                {"id": doc.id, "title": doc.title, "score": passage.score}
            )
        return AgentResponse(
            answer="\n".join(lines), action="answered", sources=sources
        )
