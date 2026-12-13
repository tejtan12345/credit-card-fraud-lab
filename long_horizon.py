"""Daily review-queue evaluation on the Fraud Detection Handbook simulation."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from threadpoolctl import threadpool_limits

COLUMNS = ["TRANSACTION_ID", "CUSTOMER_ID", "TERMINAL_ID", "TX_AMOUNT",
           "TX_TIME_SECONDS", "TX_TIME_DAYS", "TX_FRAUD"]


def load_archive(path, expected_sha):
    # The official archive contains pandas pickles. Never use an arbitrary archive here.
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected_sha:
        raise ValueError("Archive checksum mismatch")
    with ZipFile(path) as archive:
        names = sorted(n for n in archive.namelist() if n.endswith((".pkl", ".pickle")))
        if len(names) != 183:
            raise ValueError(f"Expected 183 daily files, found {len(names)}")
        frame = pd.concat([pd.read_pickle(archive.open(n))[COLUMNS] for n in names], ignore_index=True)
    types = {key: "int64" for key in COLUMNS if key != "TX_AMOUNT"}
    types["TX_AMOUNT"] = "float64"
    frame = frame.astype(types)
    return frame.sort_values(["TX_TIME_SECONDS", "TRANSACTION_ID"]).reset_index(drop=True), actual


def prior(matrix, window, delay=1):
    """Return per-entity sums for the previous window with a minimum day lag."""
    if window < 1 or delay < 1:
        raise ValueError("window and lag must be positive")
    cumulative = np.vstack((np.zeros((1, matrix.shape[1])), matrix.cumsum(axis=0)))
    end = np.maximum(np.arange(len(matrix)) - delay + 1, 0)
    return cumulative[end] - cumulative[np.maximum(end - window, 0)]


def features(frame, delay):
    day = frame.TX_TIME_DAYS.to_numpy(dtype=int)
    amount = frame.TX_AMOUNT.to_numpy()
    y = frame.TX_FRAUD.to_numpy(dtype=int)
    hour = frame.TX_TIME_SECONDS.to_numpy() % 86400 * (2*np.pi/86400)
    basic = pd.DataFrame({"log_amount": np.log1p(amount), "hour_sin": np.sin(hour), "hour_cos": np.cos(hour),
                          "weekend": ((day + 6) % 7 >= 5).astype(np.float32)}, dtype=np.float32)
    history = basic.copy()
    label_features = {}
    n_days = int(day.max()) + 1
    for name, column in (("customer", "CUSTOMER_ID"), ("terminal", "TERMINAL_ID")):
        ids = pd.factorize(frame[column], sort=False)[0]
        n_ids = int(ids.max()) + 1
        flat = day*n_ids + ids
        def daily(weights=None):
            return np.bincount(flat, weights=weights, minlength=n_days*n_ids).reshape(n_days, n_ids)
        counts = daily()
        totals = daily(amount)
        for width in (1, 7, 30):
            past_count = prior(counts, width)[day, ids]
            past_total = prior(totals, width)[day, ids]
            past_mean = np.divide(past_total, past_count, out=np.zeros_like(past_total), where=past_count != 0)
            history[f"{name}_count_{width}d"] = np.log1p(past_count).astype(np.float32)
            history[f"{name}_amount_vs_mean_{width}d"] = (np.log1p(amount)-np.log1p(past_mean)).astype(np.float32)
        eligible = prior(counts, 30, delay)[day, ids]
        frauds = prior(daily(y), 30, delay)[day, ids]
        label_features[f"{name}_confirmed_fraud_30d"] = np.log1p(frauds).astype(np.float32)
        label_features[f"{name}_confirmed_fraud_rate_30d"] = (frauds/(eligible+10)).astype(np.float32)
    return basic, history, history.assign(**label_features)


def day_queue(day, scores, ids, cap):
    selected = np.zeros(len(scores), dtype=bool)
    for d in np.unique(day):
        ix = np.flatnonzero(day == d)
        order = np.lexsort((ids[ix], -scores[ix]))
        selected[ix[order[:cap]]] = True
    return selected


def summary(y, flags):
    tp = int(y[flags].sum())
    alerts = int(flags.sum())
    frauds = int(y.sum())
    return {"alerts": alerts, "frauds_found": tp, "frauds_total": frauds, "false_alerts": alerts-tp,
            "missed_frauds": frauds-tp, "precision": tp/alerts if alerts else 0,
            "recall": tp/frauds if frauds else 0}


def interval(daily_delta):
    rng = np.random.default_rng(42)
    count = len(daily_delta)
    starts = rng.integers(0, count, size=(2000, int(np.ceil(count/7))))
    indices = (starts[:, :, None] + np.arange(7)) % count
    samples = daily_delta[indices.reshape(len(starts), -1)[:, :count]].mean(axis=1)
    return [float(x) for x in np.quantile(samples, [.025, .975])]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--sha256", required=True)
    p.add_argument("--output", type=Path, default=Path("results/long-horizon"))
    p.add_argument("--daily-cap", type=int, default=100)
    args = p.parse_args()
    if args.daily_cap < 1:
        p.error("daily cap must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    frame, digest = load_archive(args.data, args.sha256)
    y = frame.TX_FRAUD.to_numpy(dtype=int)
    day = frame.TX_TIME_DAYS.to_numpy(dtype=int)
    ids = frame.TRANSACTION_ID.to_numpy()
    delay = 7
    train = day <= 89
    validation = (day >= 97) & (day <= 125)
    test = day >= 133
    print(f"Loaded {len(frame):,} rows across {len(np.unique(day))} days", flush=True)
    matrices = features(frame, delay)
    test_days = np.unique(day[test])
    daily = pd.DataFrame({"day": test_days, "frauds": [int(y[day == d].sum()) for d in test_days]})
    results = {}
    arms = [
        ("logistic_current", 0, make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=400))),
        ("boosted_current", 0, None),
        ("boosted_history", 1, None),
        ("boosted_history_delayed_labels", 2, None),
    ]
    with threadpool_limits(limits=4):
        for name, idx, classifier in arms:
            x = matrices[idx]
            start = perf_counter()
            if classifier is None:
                classifier = HistGradientBoostingClassifier(max_iter=110, max_leaf_nodes=24,
                                                            early_stopping=False, random_state=42)
                classifier.fit(x[train], y[train], sample_weight=compute_sample_weight("balanced", y[train]))
            else:
                classifier.fit(x[train], y[train])
            valid_scores = classifier.predict_proba(x[validation])[:, 1]
            scores = classifier.predict_proba(x[test])[:, 1]
            on_valid = day_queue(day[validation], valid_scores, ids[validation], args.daily_cap)
            # Match the overall validation review budget with one fixed threshold.
            from benchmark import alert_threshold
            cutoff = alert_threshold(valid_scores, on_valid.mean())
            flags = day_queue(day[test], scores, ids[test], args.daily_cap)
            counts = [(int(y[test][flags & (day[test] == d)].sum())) for d in test_days]
            daily[name] = counts
            results[name] = {
                "features": x.shape[1], "elapsed_fit_predict_s": perf_counter()-start,
                "validation_queue": summary(y[validation], on_valid),
                "test_average_precision": float(average_precision_score(y[test], scores)),
                "test_daily_queue": summary(y[test], flags),
                "test_frozen_threshold": summary(y[test], scores >= cutoff),
                "test_frozen_threshold_days_over_cap": int(sum(
                    np.sum((scores >= cutoff) & (day[test] == d)) > args.daily_cap for d in test_days)),
            }
            print(name, results[name]["test_daily_queue"], flush=True)
    best = max(results, key=lambda name: results[name]["validation_queue"]["frauds_found"])
    delta = (daily[best] - daily["logistic_current"]).to_numpy()
    same_model_delta = (daily["boosted_history"] - daily["boosted_current"]).to_numpy()
    report = {
        "scope": "183-day public simulation, no production inference or economic claim",
        "data_sha256": digest, "rows": len(y), "frauds": int(y.sum()), "daily_cap": args.daily_cap,
        "customers": int(frame.CUSTOMER_ID.nunique()), "terminals": int(frame.TERMINAL_ID.nunique()),
        "assumed_label_delay_days": delay,
        "splits": {name: {"days": [int(day[mask].min()), int(day[mask].max())],
                          "transactions": int(mask.sum()), "frauds": int(y[mask].sum())}
                   for name, mask in (("train", train), ("validation", validation), ("test", test))},
        "selected_on_validation": best, "arms": results,
        "selected_delta_fraud_per_day_vs_logistic": float(delta.mean()),
        "descriptive_95pct_paired_7day_block_interval": interval(delta),
        "history_only_delta_vs_same_boosted_model": int(same_model_delta.sum()),
        "history_only_95pct_interval_per_day": interval(same_model_delta),
        "test_days_with_gain_tie_loss": [int((delta > 0).sum()), int((delta == 0).sum()), int((delta < 0).sum())],
    }
    (args.output/"metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    daily.to_csv(args.output/"daily.csv", index=False)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
