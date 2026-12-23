# Financial Transaction Fraud Classification Using PySpark

Big Data course project (team of two: Rania Abu Al-Samen and Alma Al-Omari, University of Jordan).
It uses Apache Spark (PySpark) to build a Bronze/Silver/Gold data pipeline over a large synthetic
financial-transactions dataset (PaySim) and to train and evaluate a Spark MLlib fraud classifier.

## Status

Phase 1 (proposal, submitted 5 December 2026) and the measured baseline are done. Phase 2 is the implementation phase.

- [x] Environment: Docker + Spark 4.1.3 running locally (`src/01_spark_basics.py`)
- [x] Data exploration with DataFrames and Spark SQL (`src/02_explore_paysim.py`)
- [x] Feature preparation and chronological train/validation/test split (`src/03_prepare_features.py`)
- [x] Model training: Logistic Regression (class weights) and Random Forest (`src/04_train_fraud_models.py`)
- [x] Sanity check with a one-line rule (`src/05_sanity_check_rule.py`)
- [x] Final evaluation on the test split, run once (`src/06_evaluate_model.py`)
- [x] Measured baseline of the Bronze/Silver/Gold pipeline: 1, 2 and 4 cores (`src/10_medallion_benchmark.py`)
- [x] Phase 2: five Spark SQL analyses S1 to S5, including the first join (`src/07_sql_analyses.py`)
- [x] Phase 2: preliminary tests, expected vs actual (`src/11_pipeline_tests.py`)
- [x] Phase 2: samples of the processed data (`src/08_export_samples.py`)
- [x] Phase 2: Gold partitioning experiment, round-robin instead of `repartition("split")` (`src/10_medallion_benchmark.py ... roundrobin`)
- [ ] Phase 3: optimization experiments, scalability tests, final report and presentation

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

### Sanity check for the Random Forest score (`05_sanity_check_rule.py`)

A one-line rule (TRANSFER or CASH_OUT that empties the sender's account) is scored on the train and validation splits, to show why a Random Forest can reach very high recall on PaySim. It trains nothing and reads the same Parquet folders as step 04.

```powershell
docker run --rm --cpus=4 --memory=8g -v "${PWD}:/workspace" -w /workspace fraud-spark:4.1.3 /opt/spark/bin/spark-submit --master "local[2]" --driver-memory 5g src/05_sanity_check_rule.py
```

### Final test evaluation (`06_evaluate_model.py`)

Scores the saved models on the untouched test split, once. The selected model and the decision thresholds come from `results/model_selection.json` (chosen on validation in step 04) and are never changed here. If `results/test_evaluation.json` already exists the script stops, so the test split is not reused by accident. Add `--again` at the end to force a re-run.

```powershell
docker run --rm --cpus=4 --memory=8g -v "${PWD}:/workspace" -w /workspace fraud-spark:4.1.3 /opt/spark/bin/spark-submit --master "local[2]" --driver-memory 5g src/06_evaluate_model.py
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

### Phase 2: SQL analyses, tests and samples (`07`, `11`, `08`)

These three scripts read the Silver and Gold layers made by `10_medallion_benchmark.py`, so run that first.
None of them needs NumPy, so the official image works. Run them one after the other:

```powershell
docker run --rm --cpus=4 --memory=8g -v "${PWD}:/workspace" -w /workspace spark:4.1.3-scala2.13-java17-python3-r-ubuntu /opt/spark/bin/spark-submit --master "local[2]" --driver-memory 5g src/07_sql_analyses.py
docker run --rm --cpus=4 --memory=8g -v "${PWD}:/workspace" -w /workspace spark:4.1.3-scala2.13-java17-python3-r-ubuntu /opt/spark/bin/spark-submit --master "local[2]" --driver-memory 5g src/11_pipeline_tests.py
docker run --rm --cpus=4 --memory=8g -v "${PWD}:/workspace" -w /workspace spark:4.1.3-scala2.13-java17-python3-r-ubuntu /opt/spark/bin/spark-submit --master "local[2]" --driver-memory 5g src/08_export_samples.py
```

| Script | What it does | Output |
|---|---|---|
| `07_sql_analyses.py` | S1 fraud by type, S2 fraud by day, S3 fraud when the sender is drained, S4 the 24-step window in SQL (checked against Gold), S5 a join of TRANSFER receivers with later CASH_OUT, run once as a shuffle join and once as a broadcast join | `results/sql_*.csv`, `results/sql_s5_join_plans.txt` |
| `11_pipeline_tests.py` | Cleaning rules on a deliberately dirty file, window and split borders, two fault cases, and integrity checks of the real layers | `results/pipeline_tests.csv` (expected, actual, PASS or FAIL) |
| `08_export_samples.py` | 1,000-row samples (100 fraud, 900 normal) of Silver and Gold | `sample_output/*.csv` |

To keep the Spark UI open for screenshots, add `-p 4040:4040` to the `docker run` command and `--hold 300` after the script name,
then open http://localhost:4040 while the job runs.

### Phase 2 experiment: Gold partitioning fix (`10_medallion_benchmark.py ... roundrobin`)

Phase 1 predicted that Gold does not speed up with more cores because `repartition("split")` has only three values and about 95 percent of
the rows are `train`. This run repartitions Gold into 8 equal round-robin partitions instead. It is the same script with a second argument.
It writes to its own folder (`data/processed/medallion_roundrobin`, about 760 MB, ignored by Git) and its own log (`results/gold_experiment.csv`),
so the baseline layers and `results/baseline_benchmark.csv` are not touched. Run it once per core count:

```powershell
docker run --rm --cpus=4 --memory=8g -v "${PWD}:/workspace" -w /workspace spark:4.1.3-scala2.13-java17-python3-r-ubuntu /opt/spark/bin/spark-submit --master "local[4]" --driver-memory 5g src/10_medallion_benchmark.py data/raw/PS_20174392719_1491204439457_log.csv roundrobin
docker run --rm --cpus=4 --memory=8g -v "${PWD}:/workspace" -w /workspace spark:4.1.3-scala2.13-java17-python3-r-ubuntu /opt/spark/bin/spark-submit --master "local[2]" --driver-memory 5g src/10_medallion_benchmark.py data/raw/PS_20174392719_1491204439457_log.csv roundrobin
docker run --rm --cpus=4 --memory=8g -v "${PWD}:/workspace" -w /workspace spark:4.1.3-scala2.13-java17-python3-r-ubuntu /opt/spark/bin/spark-submit --master "local[1]" --driver-memory 5g src/10_medallion_benchmark.py data/raw/PS_20174392719_1491204439457_log.csv roundrobin
```

### Report tables (`tools/build_tables.py`)

After the scripts have written `results/*.csv`, this plain Python script (no Spark needed) turns them into the LaTeX tables of the Phase 2 report,
so no number is typed by hand:

```powershell
python tools/build_tables.py
```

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
src/            Spark scripts, numbered in the order they are run
tools/          build_tables.py: result CSV files to LaTeX tables (plain Python)
report/         the Phase 2 report as an Overleaf project (main.tex, images, tables, screenshots)
data/           local data (ignored by Git)
models/         saved Spark ML models (ignored by Git)
results/        metrics, tables and benchmark logs for the report
sample_output/  small CSV samples of the processed data (Phase 2)
Dockerfile      Spark image plus NumPy, used for the modelling steps
```

Run order: `02`, `03`, `04`, `05`, `06`, `10` (creates the Bronze, Silver and Gold layers), then `07`, `11`, `08`.
