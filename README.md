# Credit Card Fraud Detection Lab

An offline fraud-screening benchmark built around a review queue. The model assigns a score to each transaction. A threshold chosen on a past validation window simulates which transactions an analyst would review.

[![Tests and chart generation](https://github.com/tejtan12345/credit-card-fraud-lab/actions/workflows/tests.yml/badge.svg)](https://github.com/tejtan12345/credit-card-fraud-lab/actions/workflows/tests.yml)

**Python · scikit-learn · pandas · NumPy · SciPy · Matplotlib · Seaborn · GitHub Actions**

| Evaluation | Data | Held-out outcome |
|---|---:|---|
| Real transactions | 284,807 | 41 of 52 frauds flagged in 156 alerts (78.85% recall, 26.28% precision) |
| Simulated analyst queue | 1,754,155 | 2,760 of 4,275 frauds flagged with 100 reviews per day (64.56% recall, 55.20% precision) |

```mermaid
flowchart LR
    A[Time-ordered transactions] --> B[Training and feature engineering]
    B --> C[Chronological validation]
    C --> D[Frozen threshold or daily top 100]
    D --> E[Held-out review metrics]
    E --> F[Matplotlib and Seaborn charts]
```

## Dataset and EDA

The ULB and Worldline dataset contains 284,807 real European card transactions over about two days in September 2013, with 492 labeled frauds (0.173%). It includes 28 anonymized PCA features, elapsed time, and transaction amount. There are no customer or merchant identifiers, so this project cannot calculate per-account velocity or account-disjoint generalization. Obtain the original data separately from [OpenML dataset 1597](https://www.openml.org/d/1597). [Dataset provenance](https://openbigdata.org/resource/credit-card-fraud-detection/)

Training-only exploration found:

- Fraud was strongly imbalanced and clustered in time. The six-hour blocks starting at elapsed hour 12 and elapsed hour 24 had 0.15% and 0.60% fraud respectively. Elapsed time is relative to dataset start.
- Fraudulent amounts had a lower median (9.91 versus 22.07), but a higher 95th percentile (524.91 versus 363.81). That overlap supports keeping amount as one feature among many.
- V17, V14, V10, and V12 had the strongest standalone average precision in training. Their original feature meanings are unavailable. The benchmark tried a top-12 feature variant and retained all 31 engineered inputs in the main selected model.
- There were 1,081 exact repeated rows. A separate rerun checked how dropping them affected model selection and the test result.

![EDA and model comparison](results/eda-and-model-selection.svg)

## Evaluation protocol

Rows are sorted by transaction time. Transactions with the same timestamp stay together. Fit models and rank features on training only, fit a sigmoid calibrator on the next window, and choose the model and threshold on the third window. Select the model that catches the most labeled fraud at a validation alert budget of 0.5%, breaking ties by average precision. Freeze the selection and threshold before evaluating the last window.

| Window | Transactions | Fraud |
|---|---:|---:|
| Train | 156,643 | 350 |
| Calibration | 42,721 | 34 |
| Policy validation | 42,719 | 56 |
| Test | 42,724 | 52 |

| Model | Validation AP | Fraud captured under 213 reviews |
|---|---:|---:|
| Gaussian Naive Bayes | 0.0456 | 0 |
| Balanced logistic regression | 0.8342 | **51** |
| Balanced random forest | **0.8628** | 50 |
| Balanced extra trees | 0.8395 | 50 |
| Weighted histogram gradient boosting | 0.8442 | 48 |
| Weighted histogram gradient boosting, 12 features | 0.8219 | 49 |

Logistic regression won under the review rule. Random forest won by average precision on validation. Naive Bayes could not assign an alert within the fixed budget without crossing a score tie.

## Held-out results

| Metric | Frozen logistic regression policy |
|---|---:|
| Average precision | 0.7247 |
| ROC AUC | 0.9739 |
| Flagged fraud | **41 of 52** |
| Recall | **78.85%** |
| Precision | **26.28%** |
| Review alerts | 156 of 42,724 transactions (0.365%) |
| False alerts / missed frauds | 115 / 11 |
| Brier score, before / after calibration | 0.03945 / 0.000472 |

The deduplicated rerun selected random forest, with **42/52 frauds caught**, 185 alerts, and AP **0.7739**. Removing duplicates changes the chronological cohort boundaries, so these are sensitivity results and do not isolate a causal effect of duplicate removal. Both runs are available below.

Amounts flagged are historical labels summed over alerted records. They are useful for offline comparison, without establishing prevented losses. The frozen threshold can exceed its validation budget under distribution shift. The held-out period has only 52 frauds and the full dataset spans two days. Production use would require longer, newer data, accounting for delayed labels and validating review capacity under drift.

## Reproduce

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python benchmark.py --data path/to/creditcard.arff
python benchmark.py --data path/to/creditcard.arff --deduplicate --output results/deduplicated
python score.py transactions.csv --output scores.csv
```

Python 3.14 was used for the recorded run. CSV input with the same columns is also supported. Batch scoring expects Time, Amount, and V1–V28. Load only a trusted model artifact generated by the benchmark. Regenerate both figures from committed aggregate results without downloading datasets or retraining.

```sh
python -m pip install -r requirements.txt -r requirements-viz.txt
python plot_results.py
python plot_long_horizon.py
```

[EDA results](results/eda.json) · [Primary metrics](results/metrics.json) · [Deduplication metrics](results/deduplicated/metrics.json) · [Test time windows](results/test_time_windows.csv) · [Deduplicated EDA](results/deduplicated/eda.json) · [Deduplicated test windows](results/deduplicated/test_time_windows.csv)

## Longer-horizon benchmark · 183 days

This is a separate backtest on the Fraud Detection Handbook's simulated dataset, with 1,754,155 transactions, 14,681 seeded frauds, 4,990 active customers and 10,000 terminals. Train on days 0–89, select on days 97–125, and evaluate on days 133–182. The gaps allow training and validation labels to mature. History features use only completed prior days. Confirmed fraud events are assumed available from the start of day t+7. No model saw the fraud-scenario ID, and no account or terminal ID was used directly as a feature.

The daily queue ranks completed-day transactions and sends up to 100 for review. This simulates batch review. A frozen-threshold comparison uses the same aggregate budget during validation but can exceed capacity on individual test days.

| Model | Validation fraud flagged (of 2,471) | Test fraud flagged (of 4,275) | Test precision | Test recall |
|---|---:|---:|---:|---:|
| Logistic, amount and time | 611 | 1,067 | 21.34% | 24.96% |
| Boosting, amount and time | 601 | 1,060 | 21.20% | 24.80% |
| Boosting + lagged customer and terminal history | 894 | 1,448 | 28.96% | 33.87% |
| Boosting + history + 7-day-lagged labels | 1,614 | **2,760** | **55.20%** | **64.56%** |

All four methods used 5,000 test review slots over 50 days. With the same model family and budget, unlabeled history added 388 true positives. The validation-selected model caught 1,693 more than the logistic baseline and beat it every test day. The mean gain was 33.86 per day, with a descriptive 7-day block interval of 32.14–35.68. The same model's frozen score threshold used 5,328 alerts and exceeded 100 on 35 days.

The evaluation reflects a simulation that deliberately injects persistent fraud patterns, so delayed feedback can be unusually predictive. The public real-card dataset is a separate benchmark and does not expose fields needed to test these history features. This experiment did not estimate actual confirmation delays or the effect of reviewing only flagged transactions on future labels.

```sh
curl -fL https://codeload.github.com/Fraud-Detection-Handbook/simulated-data-raw/zip/6e67dbd0a3bfe0d7ec33abc4bce5f37cd4ff0d6a -o fraud-handbook.zip
python long_horizon.py --data fraud-handbook.zip --sha256 d2d38596905f3e2d8d482c49d59d38aad2b1a726f8bc00dcfe6d29d3a93c043a
python plot_long_horizon.py
```

Only use the linked, checksum-matched official archive for this pickle-based dataset. [Dataset documentation](https://fraud-detection-handbook.github.io/fraud-detection-handbook/Chapter_3_GettingStarted/SimulatedDataset.html) · [Metrics](results/long-horizon/metrics.json) · [Daily data](results/long-horizon/daily.csv) · [Chart](results/long-horizon/daily-queue-backtest.svg)

![Weekly fraud recall and cumulative gains at equal review capacity](results/long-horizon/daily-queue-backtest.svg)
