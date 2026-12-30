import unittest

from app import create_app


class TestApi(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = create_app().test_client()

    def test_health(self):
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()["status"], "ok")

    def test_ask_returns_grounded_answer(self):
        response = self.client.post(
            "/ask", json={"question": "Why wash hands with soap?"}
        )
        self.assertEqual(response.status_code, 200)
        body = response.get_json()
        self.assertEqual(body["action"], "answered")
        self.assertTrue(body["sources"])
        self.assertIn("disclaimer", body)

    def test_ask_emergency(self):
        response = self.client.post("/ask", json={"question": "I can't breathe"})
        self.assertEqual(response.get_json()["action"], "emergency")

    def test_ask_missing_question_is_400(self):
        response = self.client.post("/ask", json={})
        self.assertEqual(response.status_code, 400)


if __name__ == "__main__":
    unittest.main()
