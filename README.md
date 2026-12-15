# Online Fraud Detection

Run a transaction through a fraud model or upload a CSV and download a prediction report. The Flask app runs on your computer with the bundled model. You do not need to download the training dataset just to try it.

## Run locally

Use Python 3.12. Run these commands from the project folder.

**Windows (PowerShell)**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-app.txt
.\.venv\Scripts\python.exe app.py
```

**macOS or Linux**

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-app.txt
.venv/bin/python app.py
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). Stop the server with Ctrl+C. If port 8000 is in use, start `app.py --port 8005` and open that port instead.

## Try the app

1. For a single transaction, load the low-score or high-score example and click **Run prediction**.
2. For a batch, select **Download sample CSV**, or choose a compatible file under **Upload a transaction CSV**.
3. Click **Run CSV predictions** and then **Download prediction report**. The report lists the source row number, score, review cutoff, decision, optional actual class, and any validation error.

CSV input must be UTF-8, at most 160 MiB and 300,000 records. It must include numeric `Time`, `Amount`, and `V1` through `V28` in the same feature format as the model's training data. Identical column names do not make the features equivalent. An optional `Class` column (0, 1, or blank) enables a summary of results for labeled rows. Other columns are ignored. Do not include card numbers or personal information. The local server temporarily buffers uploads for processing and does not add them to the project.

## API

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/health` | Check the app is running |
| GET | `/api/schema` | List model features and the review cutoff |
| POST | `/api/predict` | Send one transaction as JSON |
| GET | `/api/csv-template` | Download two synthetic examples |
| POST | `/api/predict-csv` | Upload multipart field `file` and receive a CSV report |

## Model results

The model was evaluated on 56,746 held-out transactions from the [ULB / Worldline credit-card fraud dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud). It caught **76 of 95 frauds** (80% recall, 78.35% precision), missed 19, and raised 21 false alarms. An always-normal baseline caught none despite 99.83% accuracy.

See [the model report](MODEL-REPORT.md) for training steps and limitations, and [the confusion matrix](benchmark/evaluation.png) for the result. This historical benchmark is not evidence of current performance. The app is a local demo, not a payment-screening or production service.

## Reproduce the benchmark and run tests

Use the same virtual environment. On Windows, replace `python` below with `.\.venv\Scripts\python.exe` unless the environment is already active; on macOS/Linux use `.venv/bin/python`.

```text
python -m pip install -r requirements-app.txt -r requirements.txt
python get_data.py
python fraud_detection.py --data data/creditcard.csv --out results/reproduced
python -m unittest discover -s tests -v
```

The raw dataset (~151 MB) is downloaded locally and is not included. Scoring the full CSV in the app also scores training rows, so use the held-out benchmark to assess performance. See [the notebook walkthrough](fraud_detection_walkthrough.ipynb) for how the results are calculated.

## Optional Docker setup

From the project folder, run `docker compose up --build`, then open `http://127.0.0.1:8000`. Use `docker compose down` to stop it. The port is bound to localhost. Docker configuration is provided; the verified run was the direct Python setup.
