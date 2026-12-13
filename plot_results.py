"""Render the benchmark's training EDA and validation results."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({"svg.fonttype": "none", "svg.hashsalt": "fraud-lab"})

base = Path("results")
eda = json.loads((base / "eda.json").read_text())
scored = json.loads((base / "metrics.json").read_text())
fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.4), layout="constrained")
buckets = eda["training_fraud_by_six_hour_block"]
sns.barplot(x=[str(x["block"] * 6) for x in buckets],
            y=[100 * x["frauds"] / x["rows"] for x in buckets],
            color="#137c8b", errorbar=None, ax=left)
left.set(xlabel="Elapsed hour at start of block", ylabel="Labeled fraud (%)", title="Training fraud rate by 6-hour block")
labels = ["Naive Bayes", "Logistic", "Random forest", "Extra trees", "HistGB", "HistGB top 12"]
values = [v["validation_policy"]["true_positives"] for v in scored["models_validation"]]
bars = right.barh(labels, values, color=["#137c8b" if m["name"] == scored["selected"] else "#8fa3ba" for m in scored["models_validation"]])
right.bar_label(bars, padding=4)
right.invert_yaxis()
right.set(xlim=(0, 58), xlabel="Fraud cases flagged (out of 56)", title="Validation under at most 213 reviews")
for axis in (left, right):
    axis.spines[["top", "right"]].set_visible(False)
fig.savefig(base / "eda-and-model-selection.svg", metadata={"Date": None})
