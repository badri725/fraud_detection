"""Reproducible fraud detection benchmark, not a production decision system."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix, f1_score,
    precision_recall_curve, precision_score, recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ["Time", *[f"V{i}" for i in range(1, 29)], "Amount"]
TARGET = "Class"
SEED = 42


def inspect_and_clean(raw):
    """Validate the schema and keep each exact feature vector at most once."""
    required = FEATURES + [TARGET]
    missing = set(required) - set(raw.columns)
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")
    frame = raw[required].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(frame.to_numpy(dtype=float)).all():
        raise ValueError("Missing or non-finite values found in required columns")
    if set(frame[TARGET].unique()) != {0, 1}:
        raise ValueError("Class must contain both binary labels: 0 and 1")
    unique = frame.drop_duplicates()
    conflicting = unique.duplicated(subset=FEATURES, keep=False)
    clean = unique.loc[~conflicting].reset_index(drop=True)
    audit = {
        "raw_rows": len(raw),
        "raw_fraud_rows": int(frame[TARGET].sum()),
        "raw_normal_rows": int((frame[TARGET] == 0).sum()),
        "exact_duplicate_rows_removed": len(frame) - len(unique),
        "conflicting_rows_removed_after_deduplication": int(conflicting.sum()),
        "usable_rows": len(clean),
        "usable_fraud_rows": int(clean[TARGET].sum()),
        "usable_normal_rows": int((clean[TARGET] == 0).sum()),
    }
    return clean, audit


def split_data(frame):
    """Seeded stratified 60/20/20 split; stratification preserves rare positives."""
    train, rest = train_test_split(
        frame, test_size=0.40, stratify=frame[TARGET], random_state=SEED
    )
    validation, test = train_test_split(
        rest, test_size=0.50, stratify=rest[TARGET], random_state=SEED
    )
    if any(set(part[TARGET].unique()) != {0, 1} for part in (train, validation, test)):
        raise ValueError("Need both classes in every split; use a larger dataset")
    return train, validation, test


def choose_threshold(y_true, scores):
    """Maximize validation fraud F1; break ties with the higher threshold."""
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    p, r = precision[:-1], recall[:-1]
    f1 = np.divide(2 * p * r, p + r, out=np.zeros_like(p), where=(p + r) > 0)
    best = np.flatnonzero(np.abs(f1 - np.max(f1)) <= 1e-12)[-1]
    return float(thresholds[best])


def evaluate(y, scores, threshold):
    pred = scores >= threshold
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "average_precision": float(average_precision_score(y, scores)),
        "true_normal": int(tn),
        "false_alarms": int(fp),
        "missed_fraud": int(fn),
        "detected_fraud": int(tp),
    }


def save_plot(out, validation, validation_scores, threshold, final):
    p, r, _ = precision_recall_curve(validation, validation_scores)
    fig, (ax, matrix) = plt.subplots(1, 2, figsize=(10.5, 4.1), layout="constrained")
    ax.step(r, p, where="post", color="#254b93", label="Logistic regression")
    ax.axhline(float(np.mean(validation)), color="gray", linestyle=":", label="Fraud rate")
    chosen = evaluate(validation, validation_scores, threshold)
    ax.scatter(chosen["recall"], chosen["precision"], color="#e04d32", zorder=3, label="Chosen threshold")
    ax.set(xlabel="Recall (share of fraud caught)", ylabel="Precision (share of alerts correct)",
           title="Validation: precision vs. recall", xlim=(0, 1.02), ylim=(0, 1.04))
    ax.legend(loc="lower left", fontsize=8)
    cells = [[final["true_normal"], final["false_alarms"]],
             [final["missed_fraud"], final["detected_fraud"]]]
    shares = np.array(cells) / np.sum(cells, axis=1, keepdims=True)
    matrix.imshow(shares, vmin=0, vmax=1, cmap="Blues")
    for i in range(2):
        for j in range(2):
            matrix.text(j, i, f"{cells[i][j]:,}", ha="center", va="center",
                        color="white" if shares[i, j] >= .55 else "#173050", fontsize=13)
    matrix.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Normal", "Fraud"],
               yticklabels=["Normal", "Fraud"], xlabel="Predicted", ylabel="Actual",
               title="Held-out test: confusion matrix")
    fig.savefig(out / "evaluation.png", dpi=155)
    plt.close(fig)


def run(csv_path, out):
    df, audit = inspect_and_clean(pd.read_csv(csv_path))
    train, validation, test = split_data(df)
    x_train, y_train = train[FEATURES], train[TARGET]
    baseline = DummyClassifier(strategy="most_frequent").fit(x_train, y_train)
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=SEED))
    model.fit(x_train, y_train)
    # Only training data fits the scaler and model. Only validation chooses the cutoff.
    y_val = validation[TARGET]
    s_val = model.predict_proba(validation[FEATURES])[:, 1]
    cutoff = choose_threshold(y_val, s_val)
    candidates = sorted({0.05, 0.10, 0.25, 0.50, cutoff})
    comparison = pd.DataFrame([evaluate(y_val, s_val, t) for t in candidates])
    comparison["selected"] = comparison.threshold == cutoff

    # Score each frozen rule on the held-out split. No choices are made from test results.
    y_test = test[TARGET]
    base_result = evaluate(y_test, baseline.predict_proba(test[FEATURES])[:, 1], 0.5)
    final_result = evaluate(y_test, model.predict_proba(test[FEATURES])[:, 1], cutoff)
    held_out = {"always_normal_baseline": base_result, "logistic_regression": final_result}
    splits = {
        key: {"rows": len(part), "fraud": int(part[TARGET].sum())}
        for key, part in (("train", train), ("validation", validation), ("test", test))
    }
    with csv_path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    summary = {
        "dataset_sha256": digest, "audit": audit, "seed": SEED, "splits": splits,
        "validation_selected": evaluate(y_val, s_val, cutoff), "held_out_test": held_out,
    }
    out.mkdir(exist_ok=True, parents=True)
    comparison.to_csv(out / "validation_thresholds.csv", index=False)
    (out / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    save_plot(out, y_val, s_val, cutoff, final_result)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Path to creditcard.csv")
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    try:
        summary = run(args.data, args.out)
    except (ValueError, OSError) as exc:
        parser.exit(2, f"Error: {exc}\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
