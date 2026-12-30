"""Embedding-free TF-IDF retrieval.

Deliberately dependency-light: this demo runs with no API keys and no
scikit-learn. In a production RAG system this layer would typically be
replaced by embeddings plus a vector database (for example FAISS, Chroma,
or a managed vector store), keeping the same retrieve(query) interface.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "how", "i", "in", "is", "it", "me", "my", "of", "on", "or",
    "should", "the", "to", "what", "when", "with", "you",
}


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS]


@dataclass
class Document:
    id: str
    title: str
    topic: str
    text: str


@dataclass
class RetrievedPassage:
    document: Document
    score: float


class TfidfRetriever:
    """Small in-memory TF-IDF index with cosine similarity."""

    def __init__(self, documents: list[Document]) -> None:
        if not documents:
            raise ValueError("knowledge base must contain at least one document")
        self.documents = documents
        self._doc_tokens = [tokenize(f"{d.title} {d.topic} {d.text}") for d in documents]
        self._idf = self._compute_idf(self._doc_tokens)
        self._doc_vectors = [self._vectorize(tokens) for tokens in self._doc_tokens]

    @staticmethod
    def _compute_idf(doc_tokens: list[list[str]]) -> dict[str, float]:
        n_docs = len(doc_tokens)
        doc_freq: Counter[str] = Counter()
        for tokens in doc_tokens:
            doc_freq.update(set(tokens))
        return {
            term: math.log((1 + n_docs) / (1 + freq)) + 1.0
            for term, freq in doc_freq.items()
        }

    def _vectorize(self, tokens: list[str]) -> dict[str, float]:
        if not tokens:
            return {}
        counts = Counter(tokens)
        vector = {
            term: (count / len(tokens)) * self._idf.get(term, 0.0)
            for term, count in counts.items()
        }
        norm = math.sqrt(sum(v * v for v in vector.values()))
        if norm == 0:
            return {}
        return {term: value / norm for term, value in vector.items()}

    def retrieve(self, query: str, top_k: int = 3) -> list[RetrievedPassage]:
        query_vector = self._vectorize(tokenize(query))
        if not query_vector:
            return []
        scored: list[RetrievedPassage] = []
        for document, doc_vector in zip(self.documents, self._doc_vectors):
            score = sum(
                weight * doc_vector.get(term, 0.0)
                for term, weight in query_vector.items()
            )
            if score > 0:
                scored.append(RetrievedPassage(document=document, score=round(score, 4)))
        scored.sort(key=lambda p: p.score, reverse=True)
        return scored[:top_k]
