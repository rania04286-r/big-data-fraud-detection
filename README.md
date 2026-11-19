# Financial Transaction Fraud Detection and Scalable Analytics Using PySpark

Big Data course project (individual). It uses Apache Spark (PySpark) to analyse a large
synthetic financial-transactions dataset (PaySim) and to train and evaluate a Spark MLlib
fraud classifier.

## Status

- [x] Environment: Docker + Spark 4.1.3 running locally (`src/01_spark_basics.py`)
- [x] Data exploration with DataFrames and Spark SQL (`src/02_explore_paysim.py`)
- [ ] Feature preparation and time-aware train/validation/test split (`src/03_prepare_features.py`)
- [ ] Model training (Logistic Regression baseline, Random Forest comparison)
- [ ] Evaluation (confusion matrix, precision, recall, F1, PR-AUC)
- [ ] Report

## Tools

Apache Spark 4.1.3 (PySpark, Spark SQL, MLlib), Docker Desktop (WSL 2), Python 3, Parquet.

## Dataset

[PaySim synthetic financial datasets](https://www.kaggle.com/datasets/ealaxi/paysim1),
simulated mobile-money transactions. It is **synthetic**, not real customer data.

Verified with Spark on the downloaded file (`02_explore_paysim.py`):

| Check | Result |
|---|---|
| Rows / columns | 6,362,620 / 11 |
| Missing values | none in any column |
| Fraud transactions | 8,213 (0.1291%) |
| Fraud by type | only `TRANSFER` (4,097) and `CASH_OUT` (4,116); none in `PAYMENT`, `CASH_IN`, `DEBIT` |
| Time range | steps 1 to 743 (1 step = 1 simulated hour) |
| Average amount | fraud about 1.47 M vs normal about 178 k |

A model that always predicts "not fraud" would be 99.87% accurate, so accuracy is not used as the main metric.

The dataset is **not stored in this repository** (too large). To reproduce:

1. Download it from Kaggle.
2. Place the CSV at `data/raw/PS_20174392719_1491204439457_log.csv`.

## How to run

Docker Desktop must be running. From the project root in PowerShell, run the steps in order:

```powershell
docker run --rm --cpus=4 --memory=4g -v "${PWD}:/workspace" -w /workspace spark:4.1.3-scala2.13-java17-python3-r-ubuntu /opt/spark/bin/spark-submit --master "local[2]" src/02_explore_paysim.py
docker run --rm --cpus=4 --memory=4g -v "${PWD}:/workspace" -w /workspace spark:4.1.3-scala2.13-java17-python3-r-ubuntu /opt/spark/bin/spark-submit --master "local[2]" src/03_prepare_features.py
```

Change only the script name at the end to run other steps.

## Design decisions

- **No leakage:** features must be known when a transaction is decided. The post-transaction balances
  (`newbalanceOrig`, `newbalanceDest`), the existing rule flag `isFlaggedFraud` and the account IDs are not used.
- **Chronological split by `step`** (train, validation, test in time order), not a random split.
- **Fit on training data only:** encoders, scalers and models are fitted on the training split.
- **Final test set is used once**, after model and threshold are chosen on validation data.

## Notes and limitations

- Spark runs in **local mode** (2 worker threads inside one container), not on a multi-node cluster.
- The data is simulated, so results do not transfer directly to real banking systems.

## Project layout

```text
src/        Spark scripts, numbered in the order they are run
data/       local data (ignored by Git)
models/     saved Spark ML models (ignored by Git)
results/    metrics, tables and figures for the report
```
