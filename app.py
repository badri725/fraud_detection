"""Local browser UI and single-transaction JSON prediction API."""
import argparse
import csv
import io
import json
from pathlib import Path
from threading import Lock

from flask import Flask, jsonify, render_template, request, send_file
from werkzeug.exceptions import BadRequest, RequestEntityTooLarge

from batch import MAX_CSV_BYTES, MAX_REQUEST_BYTES, score_csv
from predictor import FEATURES, Predictor

ROOT = Path(__file__).resolve().parent


def create_app():
    app = Flask(__name__)
    app.config.update(MAX_CONTENT_LENGTH=8192)
    predictor = Predictor.load()
    batch_lock = Lock()

    @app.after_request
    def secure_response(response):
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'"
        )
        return response

    @app.get("/")
    def home():
        return render_template("index.html", threshold=predictor.threshold)

    @app.get("/health")
    def health():
        return jsonify(status="ok", model="ulb-logistic-regression")

    @app.get("/api/schema")
    def schema():
        return jsonify(features=list(FEATURES), threshold=predictor.threshold,
                       example_type="synthetic", payload_content_type="application/json")

    @app.get("/api/examples/<case>")
    def example(case):
        if case not in ("low-score", "high-score"):
            return jsonify(error="Unknown example."), 404
        return jsonify(json.loads((ROOT / "examples" / (case + ".json")).read_text(encoding="utf-8")))

    @app.post("/api/predict")
    def predict():
        if not request.is_json:
            return jsonify(error="Use Content-Type: application/json."), 415
        try:
            features = request.get_json()
        except BadRequest:
            return jsonify(error="Invalid JSON."), 400
        except (OverflowError, RecursionError, ValueError):
            return jsonify(error="JSON is too deeply nested or contains an invalid number."), 400
        try:
            result = predictor.predict(features)
        except ValueError as exc:
            return jsonify(error=str(exc)), 400
        return jsonify(result)

    @app.get("/api/csv-template")
    def csv_template():
        text = io.StringIO(newline="")
        writer = csv.DictWriter(text, fieldnames=FEATURES)
        writer.writeheader()
        for case in ("low-score", "high-score"):
            sample = ROOT / "examples" / (case + ".json")
            writer.writerow(json.loads(sample.read_text(encoding="utf-8")))
        return send_file(io.BytesIO(text.getvalue().encode("utf-8-sig")),
                         mimetype="text/csv", as_attachment=True,
                         download_name="fraud-sample.csv", etag=False)

    @app.post("/api/predict-csv")
    def predict_csv():
        if request.mimetype != "multipart/form-data":
            return jsonify(error="Upload a CSV file using the file picker."), 415
        request.max_content_length = MAX_REQUEST_BYTES
        request.max_form_parts = 4
        if not batch_lock.acquire(blocking=False):
            return jsonify(error="Another CSV is being processed. Try again when it finishes."), 429
        try:
            upload = request.files.get("file")
            if upload is None or not (upload.filename or "").lower().endswith(".csv"):
                return jsonify(error="Choose a .csv file."), 400
            upload.stream.seek(0, io.SEEK_END)
            if upload.stream.tell() > MAX_CSV_BYTES:
                raise RequestEntityTooLarge()
            upload.stream.seek(0)
            try:
                report, summary = score_csv(upload.stream, predictor)
            except ValueError as exc:
                return jsonify(error=str(exc)), 400
            response = send_file(report, mimetype="text/csv", as_attachment=True,
                                 download_name="fraud-predictions.csv", etag=False)
            response.headers["X-Fraud-Summary"] = json.dumps(summary, separators=(",", ":"))
            return response
        finally:
            batch_lock.release()

    @app.errorhandler(RequestEntityTooLarge)
    def request_too_large(_):
        if request.endpoint == "predict_csv":
            return jsonify(error="The CSV must be 160 MiB or smaller."), 413
        return jsonify(error="Request must be 8 KB or smaller."), 413

    return app


if __name__ == "__main__":
    from waitress import serve
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--host", default="127.0.0.1", choices=("127.0.0.1", "0.0.0.0"))
    args = parser.parse_args()
    app = create_app()
    print(f"Open http://127.0.0.1:{args.port}", flush=True)
    serve(app, host=args.host, port=args.port, max_request_body_size=MAX_REQUEST_BYTES)
