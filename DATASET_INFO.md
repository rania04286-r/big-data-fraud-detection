# Dataset information

## Source

PaySim, "Synthetic Financial Datasets for Fraud Detection", on Kaggle:
https://www.kaggle.com/datasets/ealaxi/paysim1

PaySim is a simulator built from a sample of real mobile-money logs (Lopez-Rojas, Elmir and Axelsson, 2016).
The data is **synthetic**: it contains no real customers, and results do not transfer directly to real banking systems.

The file is not stored in this repository because of its size. To reproduce the project, download it from Kaggle and place it at
`data/raw/PS_20174392719_1491204439457_log.csv`.

## Size (measured with PySpark on the full file, `02_explore_paysim.py`)

| Item | Value |
|---|---|
| File | one CSV, 493,534,783 bytes (470.7 MiB) |
| Rows | 6,362,620 |
| Columns | 11 |
| Fraud rows (`isFraud` = 1) | 8,213 (0.1291 percent) |
| Normal rows | 6,354,407 |
| Time range | `step` 1 to 743 (1 step = 1 simulated hour, about 31 days) |
| Missing values | none in any column |

## Columns

| Column | Type | Meaning | Use in the pipeline |
|---|---|---|---|
| `step` | integer | hour counter | used to split by time and to build `hour_of_day` and `day` |
| `type` | string | PAYMENT, TRANSFER, CASH_OUT, CASH_IN or DEBIT | feature |
| `amount` | double | amount of the transaction | feature (log of the amount) |
| `nameOrig` | string | sender account ID | not a model feature |
| `oldbalanceOrg` | double | sender balance before the transaction | feature |
| `newbalanceOrig` | double | sender balance after the transaction | not used: known only after the transaction (leakage) |
| `nameDest` | string | receiver account ID | not a model feature, groups the 24-step window features |
| `oldbalanceDest` | double | receiver balance before the transaction | feature |
| `newbalanceDest` | double | receiver balance after the transaction | not used: known only after the transaction (leakage) |
| `isFraud` | integer | label, 1 = fraud | target |
| `isFlaggedFraud` | integer | flag set by a rule inside the simulator | not used: it is the output of another rule |

## Layers made from it (`10_medallion_benchmark.py`)

| Layer | Folder | Content |
|---|---|---|
| Bronze | `data/processed/medallion/bronze` | the raw rows as Parquet, with the explicit schema; malformed lines are kept in `_corrupt_record` |
| Quarantine | `data/processed/medallion/quarantine` | rows that break a rule, with the reason (`malformed_record`, `bad_amount`, `unknown_type`, `bad_label`, `bad_step`, `null_balance`) |
| Silver | `data/processed/medallion/silver` | valid rows without duplicates, plus `hour_of_day` and `day`, partitioned by `type` |
| Gold | `data/processed/medallion/gold` | Silver plus the 24-step window features of the receiving account and the `split` column (train, validation, test) |

The layers are large and ignored by Git. `sample_output/` holds 1,000-row samples of Silver and Gold (100 fraud rows and 900 normal rows,
chosen on purpose so that fraud is visible, so the sample does **not** show the real fraud rate).

## Chronological split

| Split | Steps | Rows | Frauds | Fraud rate |
|---|---|---|---|---|
| train | 1 to 500 | 6,061,807 | 5,561 | 0.09 percent |
| validation | 501 to 620 | 209,984 | 1,286 | 0.61 percent |
| test | 621 to 743 | 90,829 | 1,366 | 1.50 percent |

The fraud rate rises over time because the simulation produces far fewer normal transactions in later steps while fraud continues at a similar pace.
