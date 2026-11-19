# Financial Transaction Fraud Detection and Scalable Analytics Using PySpark

Big Data course project (individual). It uses Apache Spark (PySpark) to analyse a large
synthetic financial-transactions dataset (PaySim) and, in later steps, to train and evaluate
a Spark MLlib fraud classifier.

## Status

- [x] Environment: Docker + Spark 4.1.3 running locally (`src/01_spark_basics.py`)
- [ ] Data exploration with DataFrames and Spark SQL (`src/02_explore_paysim.py`)
- [ ] Feature preparation and time-aware train/validation/test split
- [ ] Model training (Logistic Regression baseline, Random Forest comparison)
- [ ] Evaluation (confusion matrix, precision, recall, F1, PR-AUC)
- [ ] Report

## Tools

Apache Spark 4.1.3 (PySpark, Spark SQL, MLlib), Docker Desktop (WSL 2), Python 3, Parquet.

## Dataset

[PaySim synthetic financial datasets](https://www.kaggle.com/datasets/ealaxi/paysim1)
(about 6.36 million simulated mobile-money transactions, fraud is roughly 0.13%).
It is **synthetic**, not real customer data.

The dataset is **not stored in this repository** (too large). To reproduce:

1. Download it from Kaggle.
2. Place the CSV at `data/raw/PS_20174392719_1491204439457_log.csv`.

## How to run

Docker Desktop must be running. From the project root in PowerShell:

```powershell
docker run --rm --cpus=4 --memory=4g -v "${PWD}:/workspace" -w /workspace spark:4.1.3-scala2.13-java17-python3-r-ubuntu /opt/spark/bin/spark-submit --master "local[2]" src/02_explore_paysim.py
```

Change only the script name at the end to run other steps.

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
