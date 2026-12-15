# Online Fraud Detection

A reproducible benchmark: can logistic regression spot rare fraudulent card transactions better than predicting “normal” every time? This is a study project, not a payment-blocking system.

View the [benchmark chart](benchmark/evaluation.png) or open [the notebook walkthrough](fraud_detection_walkthrough.ipynb) in Jupyter.

## Data and method

- Source: [ULB / Worldline Credit Card Fraud Detection on Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud). The downloader uses the same public benchmark [as mirrored by TensorFlow](https://www.tensorflow.org/tutorials/structured_data/imbalanced_data).
- The raw data contains **284,807** transactions: **492 fraud** and **284,315 normal**. The target is Class (1 = fraud, 0 = normal). Predictors are Time, Amount and anonymized V1–V28. Raw data is not distributed with the code.
- Removed 1,081 exact duplicate rows (including 19 duplicate fraud rows), leaving **283,726** rows. We deduplicate before splitting so identical feature vectors do not appear in two splits. Code also drops any feature vectors with conflicting labels; none appeared here. Without transaction IDs, we cannot prove every duplicate was a repeat of the same real transaction.
- Stratified 60/20/20 split (seed 42): train 170,235 / 284 fraud, validation 56,745 / 94 fraud, held-out test 56,746 / 95 fraud. Stratification preserves a similar fraud proportion in each split.
- Baseline: predict the training majority class. Model: StandardScaler followed by logistic regression. Only the training split fits the scaler and model.
- Validation: choose the threshold that maximizes fraud-class F1 (higher threshold wins a tie). F1 balances precision and recall; it doesn't encode the real costs of a missed fraud or unnecessary review. Then apply the frozen threshold of **0.0524** once to the held-out test set. That cutoff is a score cutoff, not a claim that scores are well-calibrated probabilities.

## Held-out results

| Metric | Always normal | Logistic regression |
| --- | ---: | ---: |
| Accuracy | 99.83% | 99.93% |
| Fraud precision | 0%* | 78.35% |
| Fraud recall | 0% | 80.00% |
| Fraud F1 | 0% | 79.17% |
| Average precision | 0.0017 | 0.7418 |
| Fraud caught | 0 | 76 |
| Fraud missed | 95 | 19 |
| False alarms | 0 | 21 |

*The baseline never raises an alert, so precision is mathematically undefined; the reporting convention here records it as zero. The model raised 97 alerts, 76 of which were true fraud. Accuracy barely moves because fraud is rare; the counts show what actually improved.

## Reproduce the run

Tested on Windows and Linux with Python 3.12 and the pinned dependencies. On Windows, open PowerShell in the extracted project folder and use Python 3.12 if available. No administrator access or execution-policy changes are needed:

    py -3.12 -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    .\.venv\Scripts\python.exe get_data.py
    .\.venv\Scripts\python.exe fraud_detection.py --data data/creditcard.csv --out results/reproduced
    .\.venv\Scripts\python.exe -m unittest discover -s tests -v

On Linux/macOS run python3.12 -m venv .venv, then use .venv/bin/python in place of the Windows executable above. If the mirror is unavailable, get creditcard.csv from Kaggle and pass its path to --data. The first download is about 150 MB. For Jupyter, select the same Python environment used for the script. The notebook’s default mode reads the included results; its final cell shows how to rerun training. 

The run writes metrics.json, validation_thresholds.csv and evaluation.png. Curated aggregate results are available under benchmark/. New runs in the instructions above write to a separate folder. See the dataset hash in benchmark/metrics.json for the exact input used.

## What this does not prove

The dataset covers two days in 2013; the random stratified split is a learning benchmark, not a future-transaction or cross-customer backtest. Customer IDs are unavailable and the preprocessing behind the supplied anonymized features cannot be independently audited here. Score calibration, performance over time, and the operational costs of fraud and false alarms were not tested. Next experiment: use time-ordered validation and test data, then compare cutoffs against a defined review budget.

## Prepare for the interview

1. Why is 99.83% accuracy a bad outcome for the baseline?
2. Why does the scaler fit on training data only?
3. Why choose a threshold with validation data rather than test data?
4. Out of 97 alerts here, which numbers explain precision and recall?
5. What would you need to test before using this model on new customers or future transactions?
