# Autonomous Medical AI Agent (Demo)

A small **Retrieval-Augmented Generation (RAG) style** demo: a Python + Flask
REST API that answers general health-information questions **only** from a
sample knowledge base, with safety guardrails that refuse diagnosis /
prescription requests and flag possible emergencies.

> ⚠️ **Honest note:** This is a rebuilt demo version of a project from my CV,
> recreated so the code can be shared and run. It uses **sample/demo data
> only**, is **not medical advice**, and is **not a production or clinically
> validated system**. No real patient data is used anywhere.

## What it demonstrates

- **RAG pipeline shape** — query → guardrails → retrieval → grounded,
  cited answer
- **Guardrails first** — emergency detection and diagnosis/prescription
  refusal run *before* retrieval, so unsafe requests never reach the
  knowledge base
- **Grounded answers** — responses quote retrieved passages with source IDs
  (`[kb-002]`); when nothing relevant is found, the agent says so instead
  of guessing
- **Runs anywhere** — TF-IDF retrieval implemented in pure Python, so it
  needs **no API keys** and no vector database to try out
- **Clean extension point** — `medical_agent/llm_stub.py` documents where a
  Gemini / LangChain / LlamaIndex generation step would plug in, using only
  retrieved passages as context

## Architecture

```mermaid
flowchart LR
    U[User question] --> API[Flask REST API<br/>POST /ask]
    API --> G{Guardrails}
    G -->|emergency| E[Emergency warning]
    G -->|diagnosis / prescription| R[Refusal + redirect<br/>to a professional]
    G -->|allowed| RET[TF-IDF retriever]
    KB[(Sample knowledge base<br/>JSON)] --> RET
    RET -->|top passages + scores| ANS[Grounded extractive answer<br/>with citations + disclaimer]
    RET -.->|optional, not required| LLM[Gemini / LangChain stub]
    LLM -.-> ANS
```

## Tech stack

- Python 3.10+
- Flask (REST API)
- Pure-Python TF-IDF + cosine similarity (no scikit-learn needed)
- `unittest` test suite

## Setup

```bash
git clone <your-repo-url>
cd autonomous-medical-ai-agent
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

The API starts on `http://127.0.0.1:5000`.

## API examples

Health check:

```bash
curl http://127.0.0.1:5000/health
```

Ask a general question:

```bash
curl -X POST http://127.0.0.1:5000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "Why is hand washing with soap important?"}'
```

Example response (trimmed):

```json
{
  "action": "answered",
  "answer": "Based on the sample knowledge base:\n- Sample demo content: Washing hands with soap... [kb-002]",
  "sources": [{"id": "kb-002", "title": "Hand hygiene (sample)", "score": 0.42}],
  "disclaimer": "Demo only: this is sample educational content, not medical advice..."
}
```

Guardrail behaviour to try:

```bash
# Emergency -> action: "emergency"
curl -X POST http://127.0.0.1:5000/ask -H "Content-Type: application/json" \
  -d '{"question": "I have chest pain and cannot breathe"}'

# Diagnosis request -> action: "refused"
curl -X POST http://127.0.0.1:5000/ask -H "Content-Type: application/json" \
  -d '{"question": "Can you diagnose me? What medicine should I take?"}'
```

## Project structure

```
autonomous-medical-ai-agent/
├── app.py                          # Flask app factory + routes
├── medical_agent/
│   ├── agent.py                    # guardrails -> retrieval -> answer
│   ├── guardrails.py               # emergency / refusal rules + disclaimer
│   ├── retrieval.py                # pure-Python TF-IDF retriever
│   ├── knowledge_base.py           # loads the sample KB
│   └── llm_stub.py                 # optional Gemini/LangChain extension point
├── data/sample_knowledge_base.json # clearly-labelled sample content
├── tests/                          # unittest suite (guardrails, agent, API)
└── docs/screenshots/               # placeholder — add your screenshots here
```

## Tests

```bash
python -m unittest discover -s tests -v
```

## Screenshots

See [`docs/screenshots/`](docs/screenshots/README.md) — placeholder with
suggested captures (health check, grounded answer, guardrail response).

## Possible next steps

- Replace TF-IDF with embeddings + a vector database (FAISS/Chroma)
- Implement the Gemini/LangChain generation step in `llm_stub.py`
- Add a simple chat UI
- Expand the knowledge base with properly licensed, reviewed content

## Author

K. Sukeshini — B.Tech CSE (2025), Hyderabad.
Interests: Generative AI, LLM agents, RAG, Python backends.
