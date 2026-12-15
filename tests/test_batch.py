import csv
import io
import json
import unittest

from app import create_app
from predictor import FEATURES


class BatchTests(unittest.TestCase):
    def setUp(self):
        self.client = create_app().test_client()

    def post(self, data, filename="test.csv"):
        return self.client.post("/api/predict-csv", data={"file": (io.BytesIO(data), filename)})

    def example(self, name):
        return self.client.get("/api/examples/" + name).json

    def test_sample_download_and_score(self):
        template = self.client.get("/api/csv-template")
        self.assertEqual(template.status_code, 200)
        self.assertIn("fraud-sample.csv", template.headers["Content-Disposition"])
        reply = self.post(template.data)
        self.assertEqual(reply.status_code, 200)
        self.assertIn("fraud-predictions.csv", reply.headers["Content-Disposition"])
        summary = json.loads(reply.headers["X-Fraud-Summary"])
        self.assertEqual([summary[key] for key in ("scored", "flagged", "not_flagged")], [2, 1, 1])

    def test_shuffled_columns_and_labeled_rows(self):
        cols = list(reversed(FEATURES)) + ["Class", "Ignored"]
        source = io.StringIO()
        writer = csv.DictWriter(source, fieldnames=cols)
        writer.writeheader()
        writer.writerow(dict(self.example("high-score"), Class=1, Ignored="=2+2"))
        writer.writerow(dict(self.example("low-score"), Class=1))
        writer.writerow(dict(self.example("low-score"), Class=0, Amount="bad"))
        result = self.post(source.getvalue().encode("utf-8-sig"))
        self.assertEqual(result.status_code, 200)
        stats = json.loads(result.headers["X-Fraud-Summary"])
        self.assertEqual([stats[x] for x in ("rows", "scored", "invalid", "true_positive", "false_negative")],
                         [3, 2, 1, 1, 1])
        rows = list(csv.DictReader(io.StringIO(result.data.decode("utf-8-sig"))))
        self.assertEqual(rows[2]["status"], "INVALID")
        self.assertIn("Amount", rows[2]["error"])
        self.assertNotIn("=2+2", result.data.decode("utf-8-sig"))

    def test_missing_columns_and_wrong_extension(self):
        self.assertIn("Missing required columns", self.post(b"Amount\n5\n").json["error"])
        self.assertEqual(self.post(b"Amount\n5\n", "data.xlsx").status_code, 400)

    def test_header_only(self):
        data = (",".join(FEATURES) + "\n").encode()
        self.assertIn("no data rows", self.post(data).json["error"])

    def test_invalid_utf8_and_duplicate_headers(self):
        self.assertEqual(self.post(b"\xff\xff").status_code, 400)
        self.assertIn("duplicate", self.post(b"Time,Time\n1,2\n").json["error"])

    def test_file_field_required(self):
        reply = self.client.post("/api/predict-csv", data={}, content_type="multipart/form-data")
        self.assertEqual(reply.status_code, 400)

    def test_wrong_content_type_is_rejected(self):
        self.assertEqual(self.client.post("/api/predict-csv", json={}).status_code, 415)

    def test_browser_ui_includes_batch_options(self):
        page = self.client.get("/")
        self.assertIn(b"csv-file", page.data)
        self.assertIn(b"Download prediction report", page.data)


if __name__ == "__main__":
    unittest.main()
