"""
03_prepare_features.py  -  Milestone 2: leakage-safe features + chronological train/validation/test split.

Run from the project root (see README.md for the full docker command), e.g.:
    spark-submit --master "local[2]" src/03_prepare_features.py

Reads : data/processed/paysim_parquet            (made by 02_explore_paysim.py)
Writes: data/processed/train_parquet, validation_parquet, test_parquet
        results/split_summary.csv                (a small table for your report)

Nothing is "learned" from the data here (no scaling, no encoding fitted on rows), so this script
cannot leak information between the splits. The learned steps (encoding, scaling, the model)
live in the Pipeline of the NEXT script and are fitted on the training split only.
"""
import csv
import os

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

IN_PATH = "data/processed/paysim_parquet"
OUT_DIR = "data/processed"
SUMMARY_CSV = "results/split_summary.csv"

# --- Split boundaries (in simulated hours, the 'step' column) --------------------------------
# train      : step <= TRAIN_END_STEP
# validation : TRAIN_END_STEP < step <= VAL_END_STEP
# test       : step > VAL_END_STEP
# The past is used to learn, the near future to tune, the far future to give the final grade.
# Look at table 1 and table 3 in the output: if a split has far too few rows or fraud cases,
# change these two numbers and run again.
TRAIN_END_STEP = 500
VAL_END_STEP = 620

spark = SparkSession.builder.appName("PaySimPrepare").getOrCreate()
spark.sparkContext.setLogLevel("ERROR")

df = spark.read.parquet(IN_PATH)

# --- 1. How do rows and fraud spread over time? ---------------------------------------------------
# We must look at this BEFORE choosing the cut-offs, so every split gets both classes.
print("\n=== 1) ROWS AND FRAUD OVER TIME (bands of 50 steps) ===")
(df.withColumn("band_start", F.floor((F.col("step") - 1) / 50) * 50 + 1)
   .groupBy("band_start")
   .agg(F.count("*").alias("rows"),
        F.sum("isFraud").alias("frauds"),
        F.round(100 * F.sum("isFraud") / F.count("*"), 3).alias("fraud_pct"))
   .orderBy("band_start")
   .show(30))

# --- 2. Build features ------------------------------------------------------------------------------
# RULE: a feature is allowed only if it is known at the moment the transaction is decided.
#
# KEPT (known before / at the transaction):
#   type, amount, oldbalanceOrg, oldbalanceDest  and features computed only from them.
# DROPPED on purpose:
#   newbalanceOrig, newbalanceDest -> only exist AFTER the money moved. In PaySim, fraud usually
#                                     empties the sender, so these almost give the answer away (leakage).
#   isFlaggedFraud                 -> output of an existing rule, not an independent fact.
#   nameOrig, nameDest             -> account IDs: millions of unique values, the model would memorise them.
#   step (as a feature)            -> a clock that keeps growing; the future will have step values the
#                                     model never saw. We keep it ONLY for splitting, and use hour_of_day.
features = df.select(
    "step", "type", "amount", "oldbalanceOrg", "oldbalanceDest", "isFraud",
    # Simulated hour of the day (0-23). Fraud might favour certain hours.
    (F.col("step") % 24).alias("hour_of_day"),
    # How big is this transaction compared with what the sender had? (+1 avoids dividing by zero)
    (F.col("amount") / (F.col("oldbalanceOrg") + 1.0)).alias("amount_to_old_balance"),
    # 1 if the transaction takes ALL (or more than all) of the sender's money.
    (F.col("amount") >= F.col("oldbalanceOrg")).cast("int").alias("drains_origin"),
    # 1 if the sender account was already empty before the transaction.
    (F.col("oldbalanceOrg") == 0).cast("int").alias("origin_zero_balance"),
    # 1 if the receiver account was empty before the transaction.
    (F.col("oldbalanceDest") == 0).cast("int").alias("dest_zero_balance"),
)

# --- 3. Label every row with its split ----------------------------------------------------------------
features = features.withColumn(
    "split",
    F.when(F.col("step") <= TRAIN_END_STEP, "train")
     .when(F.col("step") <= VAL_END_STEP, "validation")
     .otherwise("test"),
)
features.cache()  # keep in memory: we use it for the summary AND for writing three files

print("\n=== 2) FEATURE PREVIEW ===")
features.drop("split").show(5, truncate=False)

# --- 4. Check the split ---------------------------------------------------------------------------------
print("\n=== 3) SPLIT SUMMARY ===")
summary = (features.groupBy("split")
           .agg(F.count("*").alias("rows"),
                F.sum("isFraud").alias("frauds"),
                F.round(100 * F.sum("isFraud") / F.count("*"), 4).alias("fraud_pct"),
                F.min("step").alias("first_step"),
                F.max("step").alias("last_step")))
summary.orderBy("first_step").show()

info = {r["split"]: r for r in summary.collect()}
for name in ("train", "validation", "test"):
    r = info.get(name)
    if r is None or not r["frauds"] or r["frauds"] == r["rows"]:
        raise SystemExit(
            f"STOP: the '{name}' split does not contain both classes (fraud and normal). "
            "Change TRAIN_END_STEP / VAL_END_STEP at the top of the script and run again."
        )
print("OK: every split contains both fraud and normal transactions.")

# Save the small table so it can go straight into the report.
os.makedirs(os.path.dirname(SUMMARY_CSV), exist_ok=True)
with open(SUMMARY_CSV, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["split", "rows", "frauds", "fraud_pct", "first_step", "last_step"])
    for name in ("train", "validation", "test"):
        r = info[name]
        w.writerow([name, r["rows"], r["frauds"], r["fraud_pct"], r["first_step"], r["last_step"]])
print("Saved", SUMMARY_CSV)

# --- 5. Do the new features separate fraud from normal? (training split only) ------------------------------
# Looking at the TRAIN split only keeps the validation/test data untouched.
print("\n=== 4) AVERAGE FEATURE VALUES: FRAUD vs NORMAL (train split only) ===")
(features.filter(F.col("split") == "train")
         .groupBy("isFraud")
         .agg(F.round(F.avg("drains_origin"), 4).alias("avg_drains_origin"),
              F.round(F.avg("origin_zero_balance"), 4).alias("avg_origin_zero_balance"),
              F.round(F.avg("dest_zero_balance"), 4).alias("avg_dest_zero_balance"),
              F.round(F.avg("amount_to_old_balance"), 4).alias("avg_amount_to_old_balance"))
         .orderBy("isFraud")
         .show(truncate=False))

# --- 6. Save the three splits as Parquet ---------------------------------------------------------------------
print("\n=== 5) SAVING PARQUET ===")
keep = [c for c in features.columns if c != "split"]
for name in ("train", "validation", "test"):
    path = f"{OUT_DIR}/{name}_parquet"
    features.filter(F.col("split") == name).select(keep).write.mode("overwrite").parquet(path)
    print(f"Saved {name:<10} -> {path}  ({spark.read.parquet(path).count():,} rows)")

spark.stop()