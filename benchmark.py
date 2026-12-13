"""Chronological fraud evaluation on ULB/OpenML 1597."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from threadpoolctl import threadpool_limits

RAW = ["Time", *[f"V{i}" for i in range(1, 29)], "Amount"]
LABEL = "Class"
SEED = 42


def load(path):
    if path.suffix.lower() == ".arff":
        with path.open("rb") as f:
            skip = next(i + 1 for i, line in enumerate(f) if line.strip().lower() == b"@data")
        frame = pd.read_csv(path, skiprows=skip, names=RAW + [LABEL], quotechar="'")
    else:
        frame = pd.read_csv(path)
    frame.columns = [str(c).strip().capitalize() for c in frame.columns]
    frame = frame[RAW + [LABEL]].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(frame.to_numpy()).all() or not set(frame[LABEL].unique()) <= {0, 1}:
        raise ValueError("Invalid values or labels")
    if (frame[["Time", "Amount"]] < 0).any().any():
        raise ValueError("Negative time or amount")
    return frame.sort_values("Time", kind="stable").reset_index(drop=True)


def split(frame):
    times = frame["Time"].to_numpy()
    cuts = [0] + [int(np.searchsorted(times, times[int(len(times)*q)], side="left"))
                  for q in (.55, .70, .85)] + [len(times)]
    blocks = [frame.iloc[a:b].copy() for a, b in zip(cuts, cuts[1:])]
    if any(b.empty or b[LABEL].nunique() < 2 for b in blocks):
        raise ValueError("Every time split needs both labels")
    return blocks


def feature_frame(frame):
    x = frame[RAW[1:-1]].copy()
    x["log_amount"] = np.log1p(frame["Amount"])
    hour = frame["Time"] % 86400 / 86400 * (2 * np.pi)
    x["clock_sin"] = np.sin(hour)
    x["clock_cos"] = np.cos(hour)
    return x


def alert_threshold(scores, budget):
    """Choose the lowest observed threshold that fits the budget, respecting ties."""
    values, counts = np.unique(np.asarray(scores)[::-1], return_counts=True)
    fit = np.flatnonzero(np.cumsum(counts[::-1]) <= int(np.floor(len(scores)*budget)))
    return float(values[::-1][fit[-1]]) if len(fit) else float(np.nextafter(values[-1], np.inf))


def alert_stats(y, score, threshold, amount):
    alert = score >= threshold
    fraud = y == 1
    tp = int(np.sum(alert & fraud))
    n_alerts = int(alert.sum())
    return {"alerts": n_alerts, "true_positives": tp, "false_positives": n_alerts-tp,
            "missed_frauds": int(fraud.sum())-tp, "precision": tp/n_alerts if n_alerts else 0,
            "recall": tp/int(fraud.sum()), "alert_fraction": float(alert.mean()),
            "flagged_fraud_amount": float(amount[alert & fraud].sum()),
            "total_fraud_amount": float(amount[fraud].sum())}


def rank_metrics(y, score):
    return {"average_precision": float(average_precision_score(y, score)),
            "roc_auc": float(roc_auc_score(y, score))}


def logit(scores):
    p = np.clip(scores, 1e-7, 1-1e-7)
    return np.log(p/(1-p)).reshape(-1, 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, default=Path("results"))
    p.add_argument("--deduplicate", action="store_true", help="Sensitivity run removing exact repeated rows")
    p.add_argument("--budget", type=float, default=.005)
    args = p.parse_args()
    if not 0 < args.budget < 1:
        p.error("budget must be between zero and one")
    args.output.mkdir(parents=True, exist_ok=True)
    frame = load(args.data)
    original_rows, original_frauds = len(frame), int(frame[LABEL].sum())
    duplicate_rows = int(frame.duplicated().sum())
    if args.deduplicate:
        frame = frame.drop_duplicates().reset_index(drop=True)
    train, calibration, validation, test = split(frame)
    names = ("training", "calibration", "policy_validation", "test")
    summary = {name: {"rows": len(b), "frauds": int(b[LABEL].sum()),
                      "start_second": float(b.Time.min()), "end_second": float(b.Time.max())}
               for name, b in zip(names, (train, calibration, validation, test))}
    x, y = feature_frame(train), train[LABEL].to_numpy()
    # Fixed training-only feature ranking. The sign with larger AP is more discriminative.
    rank = sorted(((c, max(average_precision_score(y, x[c]), average_precision_score(y, -x[c])))
                   for c in x), key=lambda row: (-row[1], row[0]))
    top = [c for c, _ in rank[:12]]
    eda = {"full_summary": {"rows": original_rows, "frauds": original_frauds,
                            "exact_duplicate_rows": duplicate_rows, "removed_duplicates": args.deduplicate},
           "splits": summary,
           "train_missing": int(train.isna().sum().sum()),
           "training_amount_quantiles_by_class": {
               str(k): {str(q): float(v) for q, v in g.Amount.quantile([.25,.5,.75,.95]).items()}
               for k, g in train.groupby(LABEL)},
           "training_fraud_by_six_hour_block": [
               {"block": int(k), "rows": len(g), "frauds": int(g[LABEL].sum())}
               for k, g in train.groupby(train.Time // 21600)],
           "train_univariate_ap": rank, "reduced_features": top}
    (args.output/"eda.json").write_text(json.dumps(eda, indent=2), encoding="utf-8")
    xt, xc, xv = [feature_frame(b) for b in (test, calibration, validation)]
    yt, yc, yv = [b[LABEL].to_numpy() for b in (test, calibration, validation)]
    columns = list(x)
    models = [
        ("gaussian_nb", GaussianNB(), columns),
        ("logistic_balanced", make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=500)), columns),
        ("random_forest", RandomForestClassifier(n_estimators=80, max_depth=15, min_samples_leaf=3,
                        class_weight="balanced_subsample", random_state=SEED, n_jobs=4), columns),
        ("extra_trees", ExtraTreesClassifier(n_estimators=100, min_samples_leaf=3, class_weight="balanced",
                        random_state=SEED, n_jobs=4), columns),
        ("hist_gradient_boosting", HistGradientBoostingClassifier(max_iter=140, max_leaf_nodes=20,
                        early_stopping=False, random_state=SEED), columns),
        ("hist_gradient_boosting_top12", HistGradientBoostingClassifier(max_iter=140, max_leaf_nodes=20,
                        early_stopping=False, random_state=SEED), top),
    ]
    table = []
    artifacts = {}
    with threadpool_limits(limits=4):
        for name, model, cols in models:
            start = perf_counter()
            if name.startswith("hist_"):
                model.fit(x[cols], y, sample_weight=compute_sample_weight("balanced", y))
            else:
                model.fit(x[cols], y)
            elapsed = perf_counter() - start
            cal = LogisticRegression().fit(logit(model.predict_proba(xc[cols])[:, 1]), yc)
            raw = model.predict_proba(xv[cols])[:, 1]
            valid = cal.predict_proba(logit(raw))[:, 1]
            cutoff = alert_threshold(valid, args.budget)
            record = dict(name=name, features=len(cols), fit_seconds=elapsed,
                          validation=rank_metrics(yv, valid),
                          validation_policy=alert_stats(yv, valid, cutoff, validation.Amount.to_numpy()),
                          threshold=cutoff)
            table.append(record)
            artifacts[name] = (model, cal, cols, cutoff)
            print(name, record["validation"]["average_precision"], flush=True)
        best = min(table, key=lambda r: (-r["validation_policy"]["true_positives"],
                                        -r["validation"]["average_precision"], r["name"]))
        model, cal, cols, cutoff = artifacts[best["name"]]
        raw = model.predict_proba(xt[cols])[:, 1]
        score = cal.predict_proba(logit(raw))[:, 1]
    score_table = test[["Time", "Amount", LABEL]].assign(score=score, alert=score >= cutoff)
    score_table.groupby(score_table.Time // 14400).agg(
        transactions=("Class","size"), frauds=("Class","sum"), alerts=("alert","sum")
    ).to_csv(args.output/"test_time_windows.csv")
    with args.data.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    report = {"data_sha256": digest, "deduplicated": args.deduplicate,
              "budget": args.budget, "selection": "max validation frauds captured within alert budget, then validation AP",
              "splits": summary, "models_validation": table, "selected": best["name"],
              "test": {**rank_metrics(yt, score), "prevalence": float(yt.mean()),
                       "brier": float(brier_score_loss(yt, score)),
                       "uncalibrated_brier": float(brier_score_loss(yt, raw)),
                       "policy": alert_stats(yt, score, cutoff, test.Amount.to_numpy())}}
    (args.output/"metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    joblib.dump({"model": model, "calibrator": cal, "columns": cols,
                 "threshold": cutoff, "name": best["name"]}, args.output/"model.joblib")
    print(json.dumps({"selected":best["name"],"test":report["test"]},indent=2), flush=True)


if __name__ == "__main__":
    main()
