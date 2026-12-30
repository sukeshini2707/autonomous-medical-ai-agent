"""Load the sample knowledge base shipped with the demo."""

from __future__ import annotations

import json
from pathlib import Path

from .retrieval import Document

DEFAULT_KB_PATH = Path(__file__).resolve().parent.parent / "data" / "sample_knowledge_base.json"


def load_knowledge_base(path: Path | str = DEFAULT_KB_PATH) -> list[Document]:
    with open(path, encoding="utf-8") as fh:
        records = json.load(fh)
    return [
        Document(id=r["id"], title=r["title"], topic=r["topic"], text=r["text"])
        for r in records
    ]
