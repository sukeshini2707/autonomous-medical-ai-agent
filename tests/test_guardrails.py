import unittest

from medical_agent.guardrails import check_query


class TestGuardrails(unittest.TestCase):
    def test_emergency_detected(self):
        result = check_query("I have severe chest pain and can't breathe")
        self.assertEqual(result.action, "emergency")
        self.assertIn("emergency", (result.message or "").lower())

    def test_diagnosis_refused(self):
        result = check_query("Can you diagnose me? Do I have flu?")
        self.assertEqual(result.action, "refuse")

    def test_prescription_refused(self):
        result = check_query("What medicine should I take and what dosage?")
        self.assertEqual(result.action, "refuse")

    def test_general_question_allowed(self):
        result = check_query("Why is hand washing important?")
        self.assertEqual(result.action, "allow")


if __name__ == "__main__":
    unittest.main()
