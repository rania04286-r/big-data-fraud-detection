# Financial Transaction Fraud Classification Using PySpark

Big Data course project (team of two: Rania Abu Al-Samen and Alma Al-Omari, University of Jordan).
It uses Apache Spark (PySpark) to build a Bronze/Silver/Gold data pipeline over a large synthetic
financial-transactions dataset (PaySim) and to train and evaluate a Spark MLlib fraud classifier.

## Status

- [x] Environment: Docker + Spark 4.1.3 running locally (`src/01_spark_basics.py`)
- [x] Data exploration with DataFrames and Spark SQL (`src/02_explore_paysim.py`)
- [x] Feature preparation and chronological train/validation/test split (`src/03_prepare_features.py`)
- [ ] Measured baseline of the Bronze/Silver/Gold pipeline: 1, 2 and 4 cores (`src/10_medallion_benchmark.py`)
- [ ] Model training: Logistic Regression (class weights) and Random Forest (`src/04_train_fraud_models.py`)
- [ ] Final evaluation on the test split (confusion matrix, precision, recall, F1, PR-AUC)
- [ ] Report

## Tools

Apache Spark 4.1.3 (PySpark, Spark SQL, MLlib), Docker Desktop (WSL 2), Python 3, NumPy, Parquet.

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

Chronological split (`03_prepare_features.py`, see `results/split_summary.csv`):

| Split | Steps | Rows | Frauds | Fraud rate |
|---|---|---|---|---|
| train | 1-500 | 6,061,807 | 5,561 | 0.09% |
| validation | 501-620 | 209,984 | 1,286 | 0.61% |
| test | 621-743 | 90,829 | 1,366 | 1.50% |

The fraud rate rises over time because the simulation produces far fewer normal transactions in later
steps while fraud continues at a similar pace. Precision depends on this base rate, so results are
compared within the same split and reported next to the fraud rate of that split.

The dataset is **not stored in this repository** (too large). To reproduce:

1. Download it from Kaggle.
2. Place the CSV at `data/raw/PS_20174392719_1491204439457_log.csv`.

## How to run

Docker Desktop must be running. All commands are run from the project root in PowerShell.

Steps 01 to 03 use the official Spark image:

```powershell
docker run --rm --cpus=4 --memory=4g -v "${PWD}:/workspace" -w /workspace spark:4.1.3-scala2.13-java17-python3-r-ubuntu /opt/spark/bin/spark-submit --master "local[2]" src/02_explore_paysim.py
docker run --rm --cpus=4 --memory=4g -v "${PWD}:/workspace" -w /workspace spark:4.1.3-scala2.13-java17-python3-r-ubuntu /opt/spark/bin/spark-submit --master "local[2]" src/03_prepare_features.py
```

Spark MLlib needs NumPy, which the official image does not include. Build the project image once
(it adds NumPy, see `Dockerfile`), then use it for the modelling steps:

```powershell
docker build -t fraud-spark:4.1.3 .
docker run --rm --cpus=4 --memory=8g -v "${PWD}:/workspace" -w /workspace fraud-spark:4.1.3 /opt/spark/bin/spark-submit --master "local[2]" --driver-memory 5g src/04_train_fraud_models.py
```

### Measured baseline (`10_medallion_benchmark.py`)

The proposal's targets are based on numbers measured here, not guessed. The script runs the whole
Bronze -> Silver -> Gold pipeline and measures itself. It needs no NumPy, so the official image works:

```powershell
docker run --rm --cpus=4 --memory=8g -v "${PWD}:/workspace" -w /workspace spark:4.1.3-scala2.13-java17-python3-r-ubuntu /opt/spark/bin/spark-submit --master "local[4]" --driver-memory 5g src/10_medallion_benchmark.py
docker run --rm --cpus=4 --memory=8g -v "${PWD}:/workspace" -w /workspace spark:4.1.3-scala2.13-java17-python3-r-ubuntu /opt/spark/bin/spark-submit --master "local[2]" --driver-memory 5g src/10_medallion_benchmark.py
docker run --rm --cpus=4 --memory=8g -v "${PWD}:/workspace" -w /workspace spark:4.1.3-scala2.13-java17-python3-r-ubuntu /opt/spark/bin/spark-submit --master "local[1]" --driver-memory 5g src/10_medallion_benchmark.py
```

Each run appends one row to `results/baseline_benchmark.csv` (timings, records/s, file sizes and
counts, shuffle and spill bytes, partition-skew ratios) and overwrites `results/baseline_benchmark_last.json`.
It also checks that Bronze = Silver + quarantined + duplicates, and that the Gold split sizes match
`results/split_summary.csv`.

## Design decisions

- **No leakage:** features must be known when a transaction is decided. The post-transaction balances
  (`newbalanceOrig`, `newbalanceDest`), the existing rule flag `isFlaggedFraud` and the account IDs are not used.
- **Chronological split by `step`** (train, validation, test in time order), not a random split.
- **Fit on training data only:** the category encoder and the models are fitted on the training split.
- **Class imbalance:** training rows are weighted so that fraud and normal transactions carry equal total weight.
- **Decision threshold** is chosen on the validation split (best F1), then frozen.
- **Final test set is used once**, after the model and threshold are chosen.

## Notes and limitations

- Spark runs in **local mode** (1 to 4 worker threads inside one container), not on a multi-node cluster.
- Benchmark numbers depend on the laptop they were measured on. The script records the Spark master, core count and driver memory in each row; note the laptop model and Docker limits (`--cpus`, `--memory`) next to the results in the report.
- The data is simulated, so results do not transfer directly to real banking systems.

## Project layout

```text
src/        Spark scripts, numbered in the order they are run
data/       local data (ignored by Git)
models/     saved Spark ML models (ignored by Git)
results/    metrics, tables and figures for the report
Dockerfile  Spark image plus NumPy, used for the modelling steps
```
