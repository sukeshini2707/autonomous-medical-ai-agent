"""Flask REST API for the Autonomous Medical AI Agent demo.

Run:  python app.py   (then see README for curl examples)
"""

from __future__ import annotations

from flask import Flask, jsonify, request

from medical_agent import MedicalInfoAgent
from medical_agent.guardrails import DISCLAIMER


def create_app(agent: MedicalInfoAgent | None = None) -> Flask:
    app = Flask(__name__)
    agent = agent or MedicalInfoAgent()

    @app.get("/")
    def index():
        return jsonify(
            {
                "service": "autonomous-medical-ai-agent (demo)",
                "endpoints": ["GET /health", "POST /ask"],
                "disclaimer": DISCLAIMER,
            }
        )

    @app.get("/health")
    def health():
        return jsonify({"status": "ok"})

    @app.post("/ask")
    def ask():
        payload = request.get_json(silent=True) or {}
        question = payload.get("question", "")
        if not isinstance(question, str) or not question.strip():
            return jsonify({"error": "JSON body must include a non-empty 'question' string."}), 400
        return jsonify(agent.answer(question).to_dict())

    return app


if __name__ == "__main__":
    create_app().run(host="127.0.0.1", port=5000, debug=False)
