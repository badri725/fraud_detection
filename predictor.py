"""Inference for the fraud benchmark without loading executable model files."""
from dataclasses import dataclass
import json
import math
from pathlib import Path

FEATURES = ("Time", *(f"V{i}" for i in range(1, 29)), "Amount")
MODEL_PATH = Path(__file__).resolve().parent / "model" / "logistic-regression.json"


def _number(value):
    # The size guard also rejects enormous JSON integers before float conversion.
    if type(value) not in (int, float) or not (-1e9 <= value <= 1e9):
        raise ValueError("must be a finite number between -1e9 and 1e9")
    return float(value)


@dataclass(frozen=True)
class Predictor:
    mean: tuple
    scale: tuple
    coef: tuple
    intercept: float
    threshold: float

    @classmethod
    def load(cls, path=MODEL_PATH):
        raw = json.loads(path.read_text(encoding="utf-8"))
        if raw["schema_version"] != 1 or raw["features"] != list(FEATURES):
            raise ValueError("Unsupported model schema or feature order")
        vectors = [tuple(_number(v) for v in raw[key]) for key in ("mean", "scale", "coef")]
        threshold = _number(raw["threshold"])
        if any(len(v) != len(FEATURES) for v in vectors) or any(x <= 0 for x in vectors[1]):
            raise ValueError("Invalid model vector length or scale")
        if not 0 < threshold < 1:
            raise ValueError("Invalid model threshold")
        return cls(*vectors, _number(raw["intercept"]), threshold)

    def predict(self, features):
        if not isinstance(features, dict):
            raise ValueError("Send a JSON object containing the transaction features.")
        missing = [name for name in FEATURES if name not in features]
        extra = [name for name in features if name not in FEATURES]
        if missing or extra:
            details = []
            if missing:
                details.append("Missing: " + ", ".join(missing))
            if extra:
                details.append(f"Unexpected feature names: {len(extra)}")
            raise ValueError(". ".join(details) + ".")
        terms = []
        for name, mean, scale, coef in zip(FEATURES, self.mean, self.scale, self.coef):
            try:
                value = _number(features[name])
            except ValueError as exc:
                raise ValueError(f"{name} {exc}.") from None
            if name in ("Amount", "Time") and value < 0:
                raise ValueError(f"{name} cannot be negative.")
            terms.append(((value - mean) / scale) * coef)
        logit = math.fsum([self.intercept, *terms])
        if logit >= 0:
            score = 1 / (1 + math.exp(-logit))
        else:
            exp = math.exp(logit)
            score = exp / (1 + exp)
        return {"decision": "flag_for_review" if score >= self.threshold else "not_flagged",
                "score": score, "threshold": self.threshold, "model": "ulb-logistic-regression"}
