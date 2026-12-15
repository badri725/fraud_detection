import json
from pathlib import Path
import unittest

from app import create_app
from predictor import FEATURES

ROOT = Path(__file__).resolve().parents[1]


class AppTests(unittest.TestCase):
    def setUp(self):
        self.client = create_app().test_client()
        self.sample = json.loads((ROOT / "examples" / "low-score.json").read_text())

    def test_browser_page_and_assets(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Online Fraud Detection", response.data)
        self.assertIn(b"load-low", response.data)
        self.assertIn(b"predict-form", response.data)
        self.assertEqual(response.headers["Cache-Control"], "no-store")
        for url in ("/static/app.js", "/static/app.css"):
            with self.client.get(url) as asset:
                self.assertEqual(asset.status_code, 200)

    def test_health_and_schema(self):
        self.assertEqual(self.client.get("/health").json["status"], "ok")
        self.assertEqual(self.client.get("/api/schema").json["features"], list(FEATURES))

    def test_both_examples_end_to_end_through_api(self):
        for name, expected in [("low-score", "not_flagged"), ("high-score", "flag_for_review")]:
            example = self.client.get(f"/api/examples/{name}")
            self.assertEqual(example.status_code, 200)
            response = self.client.post("/api/predict", json=example.json)
            self.assertEqual(response.status_code, 200)
            result = response.json
            self.assertEqual(result["decision"], expected)
            self.assertEqual(result["score"] >= result["threshold"], expected == "flag_for_review")
        self.assertEqual(self.client.get("/api/examples/unknown").status_code, 404)

    def test_reject_missing_and_extra_features(self):
        data = self.sample.copy()
        data.pop("Amount")
        data["unknown"] = 0
        response = self.client.post("/api/predict", json=data)
        self.assertEqual(response.status_code, 400)
        self.assertIn("Missing: Amount", response.json["error"])
        self.assertIn("Unexpected", response.json["error"])

    def test_reject_bad_values(self):
        for invalid in [True, "5", None, -1, float("nan"), float("inf"), 10**100]:
            with self.subTest(invalid=invalid):
                response = self.client.post("/api/predict", json={**self.sample, "Amount": invalid})
                self.assertEqual(response.status_code, 400)
                self.assertIn("Amount", response.json["error"])

    def test_reject_invalid_body(self):
        self.assertEqual(self.client.post("/api/predict", json=[]).status_code, 400)
        self.assertEqual(self.client.post("/api/predict", data="{", content_type="application/json").status_code, 400)
        self.assertEqual(self.client.post("/api/predict", data="hello").status_code, 415)

    def test_reject_oversized_body(self):
        response = self.client.post("/api/predict", data="x" * 8193, content_type="application/json")
        self.assertEqual(response.status_code, 413)
        self.assertIn("8 KB", response.json["error"])


if __name__ == "__main__":
    unittest.main()
