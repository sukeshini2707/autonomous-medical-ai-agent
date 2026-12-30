import unittest

from medical_agent import MedicalInfoAgent
from medical_agent.retrieval import TfidfRetriever, tokenize
from medical_agent.knowledge_base import load_knowledge_base


class TestRetrieval(unittest.TestCase):
    def test_tokenize_removes_stopwords(self):
        self.assertEqual(tokenize("What is hydration?"), ["hydration"])

    def test_retrieves_relevant_document(self):
        retriever = TfidfRetriever(load_knowledge_base())
        results = retriever.retrieve("hand washing soap germs")
        self.assertTrue(results)
        self.assertEqual(results[0].document.id, "kb-002")


class TestAgent(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.agent = MedicalInfoAgent()

    def test_answered_with_sources_and_disclaimer(self):
        response = self.agent.answer("How does drinking water help hydration?")
        self.assertEqual(response.action, "answered")
        self.assertTrue(response.sources)
        self.assertIn("not medical advice", response.disclaimer)

    def test_emergency_short_circuits_retrieval(self):
        response = self.agent.answer("I have chest pain")
        self.assertEqual(response.action, "emergency")
        self.assertEqual(response.sources, [])

    def test_diagnosis_refused(self):
        response = self.agent.answer("Please diagnose my fever, do I have dengue?")
        self.assertEqual(response.action, "refused")

    def test_unknown_topic_no_guess(self):
        response = self.agent.answer("Explain quantum chromodynamics lattice gauge")
        self.assertEqual(response.action, "no_match")
        self.assertEqual(response.sources, [])

    def test_empty_question(self):
        self.assertEqual(self.agent.answer("  ").action, "no_match")


if __name__ == "__main__":
    unittest.main()
