"""Score a CSV with a trusted model artifact produced by benchmark.py."""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from benchmark import RAW, feature_frame, logit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("transactions", type=Path)
    parser.add_argument("--model", type=Path, default=Path("results/model.joblib"))
    parser.add_argument("--output", type=Path, default=Path("scored.csv"))
    args = parser.parse_args()
    frame = pd.read_csv(args.transactions)
    features = frame[RAW].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(features.to_numpy()).all() or (features[["Time", "Amount"]] < 0).any().any():
        parser.error("Expected finite numeric inputs and nonnegative Time and Amount")
    model = joblib.load(args.model)
    raw = model["model"].predict_proba(feature_frame(features)[model["columns"]])[:, 1]
    score = model["calibrator"].predict_proba(logit(raw))[:, 1]
    pd.DataFrame({"fraud_score": score, "review_flag": score >= model["threshold"]}).to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
