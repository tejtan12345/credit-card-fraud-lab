"""Plot fixed-cap benchmark performance by test week."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({"svg.fonttype": "none", "svg.hashsalt": "fraud-lab"})

out = Path("results/long-horizon")
data = pd.read_csv(out / "daily.csv")
report = json.loads((out / "metrics.json").read_text())
winner = report["selected_on_validation"]
base = "logistic_current"
weekly = data.groupby((data["day"] - data["day"].min()) // 7)[["frauds", base, winner]].sum()
fig, (left, right) = plt.subplots(1, 2, figsize=(11.5, 4.2), layout="constrained")
sns.lineplot(x=weekly.index + 1, y=weekly[base] / weekly["frauds"], marker="o", ax=left, label="Logistic, current transaction", color="#8354a2")
sns.lineplot(x=weekly.index + 1, y=weekly[winner] / weekly["frauds"], marker="o", ax=left, label="Validation-selected model", color="#13888a")
left.set(xlabel="Held-out week (last week may be partial)", ylabel="Fraction of fraud flagged",
         ylim=(0, 1), title="Weekly recall with equal review capacity")
left.legend(frameon=False, fontsize=8)
right.plot(data["day"], (data[winner] - data[base]).cumsum(), color="#13888a")
right.axhline(0, color="#777777", linewidth=0.8)
right.set(xlabel="Simulation day", ylabel="Additional frauds flagged", title="Cumulative gain over logistic baseline")
for ax in (left, right):
    ax.spines[["top", "right"]].set_visible(False)
fig.savefig(out / "daily-queue-backtest.svg", metadata={"Date": None})
