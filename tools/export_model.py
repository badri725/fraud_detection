"""Refit the original training pipeline and export numeric coefficients for inference."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fraud_detection import FEATURES, TARGET, SEED, inspect_and_clean, split_data, choose_threshold
from predictor import Predictor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="New output directory")
    args = parser.parse_args()
    raw = pd.read_csv(args.data)
    cleaned, _ = inspect_and_clean(raw)
    train, validation, _ = split_data(cleaned)
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=SEED))
    model.fit(train[FEATURES], train[TARGET])
    scaler, classifier = tuple(model.named_steps.values())
    threshold = choose_threshold(validation[TARGET], model.predict_proba(validation[FEATURES])[:, 1])
    with args.data.open("rb") as raw_file:
        sha = hashlib.file_digest(raw_file, "sha256").hexdigest()
    pack = {"schema_version": 1, "features": FEATURES, "mean": scaler.mean_.tolist(),
            "scale": scaler.scale_.tolist(), "coef": classifier.coef_[0].tolist(),
            "intercept": float(classifier.intercept_[0]), "threshold": threshold,
            "dataset_sha256": sha, "split_seed": SEED}
    args.output.mkdir(parents=True, exist_ok=False)
    out_model = args.output / "logistic-regression.json"
    out_model.write_text(json.dumps(pack, indent=2) + "\n", encoding="utf-8")
    predictor = Predictor.load(out_model)
    # Check that the packaged model matches scikit-learn on validation rows only.
    sample = validation[FEATURES].iloc[:512]
    direct = [predictor.predict(row)["score"] for row in sample.to_dict(orient="records")]
    np.testing.assert_allclose(direct, model.predict_proba(sample)[:, 1], rtol=1e-12, atol=1e-14)
    # Deliberately synthetic feature vectors: not copied from a card transaction.
    # Move up the model's linear score along the strongest anonymized feature weights.
    synthetic = {name: 0.0 for name in FEATURES}
    synthetic.update(Time=65000.0, Amount=25.0)
    high = dict(synthetic)
    for i in np.argsort(np.abs(classifier.coef_[0]))[-6:]:
        if FEATURES[i].startswith("V"):
            high[FEATURES[i]] = float(np.sign(classifier.coef_[0][i]) * scaler.scale_[i] * 5)
    for name, row, expected in [("low-score", synthetic, "not_flagged"),
                                ("high-score", high, "flag_for_review")]:
        result = predictor.predict(row)
        if result["decision"] != expected:
            raise ValueError(f"Synthetic example {name} did not produce the expected decision")
        (args.output / (name + ".json")).write_text(json.dumps(row, indent=2) + "\n", encoding="utf-8")
    print("Exported model and synthetic examples; matched scikit-learn on 512 validation rows.")


if __name__ == "__main__":
    main()
