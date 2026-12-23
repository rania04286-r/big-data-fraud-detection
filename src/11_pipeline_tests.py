"""
11_pipeline_tests.py  -  Phase 2: preliminary tests of the pipeline (expected vs actual).

Writes: results/pipeline_tests.csv   (one row per test: id, group, test, expected, actual, status)

Run from the project root (see README.md for the full docker command), e.g.:
    spark-submit --master "local[2]" --driver-memory 5g src/11_pipeline_tests.py
Optional: keep the Spark UI alive for N seconds at the end (for screenshots):
    spark-submit --master "local[2]" --driver-memory 5g src/11_pipeline_tests.py --hold 120

Five groups of tests
    A  Cleaning rules (Silver)      a tiny CSV that is dirty ON PURPOSE: the real PaySim file is already
                                    clean (0 bad rows), so without this file the quarantine code would
                                    never be exercised.
    B  Window feature (Gold)        steps that are exactly on the 24-step border, same-step rows, and
                                    another account: proves the feature never looks at the future.
    C  Chronological split          steps 500/501 and 620/621 land in the right split.
    D  Fault cases                  a missing input file and a file with only a header.
    E  Real layers (Silver, Gold)   counts, reconciliation, both classes in every split, time order.
                                    Skipped (not failed) if the layers do not exist yet.

IMPORTANT: the rules in parts A to C are COPIED from 10_medallion_benchmark.py, so that these tests run in
seconds on a tiny file instead of re-running the whole benchmark. If you change a rule in script 10,
change it here too. Part E then checks the real layers made by script 10 itself.
"""
import argparse
import csv
import json
import os
import shutil
import sys
import tempfile

from pyspark.errors import AnalysisException
from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType, IntegerType, StringType, StructField, StructType

parser = argparse.ArgumentParser()
parser.add_argument("--root", default="data/processed/medallion", help="folder with bronze/silver/gold")
parser.add_argument("--out", default="results", help="folder where pipeline_tests.csv is written")
parser.add_argument("--expected-rows", type=int, default=6_362_620, help="rows of the full PaySim file (0 = skip)")
parser.add_argument("--expected-frauds", type=int, default=8_213, help="fraud rows of the full PaySim file (0 = skip)")
parser.add_argument("--hold", type=int, default=0, help="seconds to keep the Spark UI open at the end")
args = parser.parse_args()

TRAIN_END_STEP, VAL_END_STEP = 500, 620            # same chronological split as scripts 03 and 10
VALID_TYPES = ["PAYMENT", "TRANSFER", "CASH_OUT", "CASH_IN", "DEBIT"]
BUSINESS_COLS = ["step", "type", "amount", "nameOrig", "oldbalanceOrg", "newbalanceOrig",
                 "nameDest", "oldbalanceDest", "newbalanceDest", "isFraud", "isFlaggedFraud"]
SCHEMA = StructType([
    StructField("step", IntegerType(), True), StructField("type", StringType(), True),
    StructField("amount", DoubleType(), True), StructField("nameOrig", StringType(), True),
    StructField("oldbalanceOrg", DoubleType(), True), StructField("newbalanceOrig", DoubleType(), True),
    StructField("nameDest", StringType(), True), StructField("oldbalanceDest", DoubleType(), True),
    StructField("newbalanceDest", DoubleType(), True), StructField("isFraud", IntegerType(), True),
    StructField("isFlaggedFraud", IntegerType(), True),
    StructField("_corrupt_record", StringType(), True),
])

spark = SparkSession.builder.appName("PaySimPipelineTests").getOrCreate()
sc = spark.sparkContext
sc.setLogLevel("ERROR")
print(f"\nSpark {spark.version} | master: {sc.master} | cores: {sc.defaultParallelism}")

# --- A tiny test harness: every check() call adds one row to the result table -----------------------
results = []


def check(test_id, group, name, expected, actual):
    ok = expected == actual
    results.append([test_id, group, name, str(expected), str(actual), "PASS" if ok else "FAIL"])
    print(f"  [{'PASS' if ok else 'FAIL'}] {test_id} {name}\n         expected: {expected}\n         actual  : {actual}")


def skipped(test_id, group, name, why):
    results.append([test_id, group, name, "-", why, "SKIPPED"])
    print(f"  [SKIPPED] {test_id} {name}: {why}")


# --- The cleaning rules, copied from 10_medallion_benchmark.py ----------------------------------------
def read_bronze(csv_path, parquet_path):
    """CSV -> Bronze Parquet with the explicit schema; bad lines are kept in _corrupt_record."""
    raw = (spark.read.schema(SCHEMA).option("header", True).option("mode", "PERMISSIVE")
           .option("columnNameOfCorruptRecord", "_corrupt_record").csv(csv_path))
    raw.write.mode("overwrite").parquet(parquet_path)
    return spark.read.parquet(parquet_path)


def flag_rows(b):
    t = F.col("type")
    return b.withColumn(
        "quarantine_reason",
        F.when(F.col("_corrupt_record").isNotNull(), "malformed_record")
         .when(F.col("amount").isNull() | (F.col("amount") < 0), "bad_amount")
         .when(t.isNull() | ~t.isin(VALID_TYPES), "unknown_type")
         .when(F.col("isFraud").isNull() | ~F.col("isFraud").isin(0, 1), "bad_label")
         .when(F.col("step").isNull() | (F.col("step") < 1), "bad_step")
         .when(F.col("oldbalanceOrg").isNull() | F.col("newbalanceOrig").isNull()
               | F.col("oldbalanceDest").isNull() | F.col("newbalanceDest").isNull(), "null_balance"))


def good_rows(b):
    return flag_rows(b).filter(F.col("quarantine_reason").isNull()).select(BUSINESS_COLS)


def add_time_columns(d):
    return (d.withColumn("hour_of_day", F.col("step") % 24)
             .withColumn("day", (F.floor((F.col("step") - 1) / 24) + 1).cast("int")))


def enrich(d):
    return add_time_columns(d.dropDuplicates())


def split_column(d):
    return d.withColumn("split", F.when(F.col("step") <= TRAIN_END_STEP, "train")
                                  .when(F.col("step") <= VAL_END_STEP, "validation").otherwise("test"))


def add_window_features(d):
    w = Window.partitionBy("nameDest").orderBy("step").rangeBetween(-24, -1)
    return (d.withColumn("dest_txn_count_24h", F.count(F.lit(1)).over(w))
             .withColumn("dest_amount_sum_24h", F.coalesce(F.sum("amount").over(w), F.lit(0.0))))


tmp = tempfile.mkdtemp(prefix="pipeline_tests_")      # lives inside the container, deleted at the end

# =====================================================================================================
# A. Cleaning rules on a deliberately dirty CSV
# =====================================================================================================
print("\n=== A) CLEANING RULES ON A TINY DIRTY FILE ===")
HEADER = "step,type,amount,nameOrig,oldbalanceOrg,newbalanceOrig,nameDest,oldbalanceDest,newbalanceDest,isFraud,isFlaggedFraud"
DIRTY_LINES = [
    "1,PAYMENT,100.0,C_GOOD1,500.0,400.0,M1,0.0,0.0,0,0",         # good
    "1,PAYMENT,100.0,C_GOOD1,500.0,400.0,M1,0.0,0.0,0,0",         # exact duplicate of the line above
    "2,TRANSFER,-5.0,C_NEGAMT,500.0,505.0,C2,0.0,0.0,0,0",        # negative amount
    "3,REFUND,50.0,C_BADTYPE,500.0,450.0,C3,0.0,0.0,0,0",         # type that does not exist
    "4,CASH_OUT,,C_NULLAMT,500.0,500.0,C4,0.0,0.0,0,0",           # amount missing
    "5,CASH_OUT,70.0,C_BADLABEL,500.0,430.0,C5,0.0,0.0,2,0",      # label is neither 0 nor 1
    "0,CASH_IN,70.0,C_BADSTEP,500.0,570.0,C6,0.0,0.0,0,0",        # step must be 1 or more
    "6,DEBIT,20.0,C_NULLBAL,,480.0,C7,0.0,0.0,0,0",               # a balance is missing
    "abc,PAYMENT,10.0,C_MALFORMED,100.0,90.0,M2,0.0,0.0,0,0",     # step is text, not a number
    "7,PAYMENT,10.0,C_SHORT",                                     # line with too few columns
    "25,TRANSFER,900.0,C_GOOD2,900.0,0.0,C8,0.0,900.0,1,0",       # good, and a fraud row
]
dirty_csv = os.path.join(tmp, "dirty.csv")
with open(dirty_csv, "w") as f:
    f.write(HEADER + "\n" + "\n".join(DIRTY_LINES) + "\n")

bronze = read_bronze(dirty_csv, os.path.join(tmp, "bronze_dirty"))
n_bronze = bronze.count()
check("A1", "Cleaning", "Bronze keeps every input line (nothing is lost on ingestion)", len(DIRTY_LINES), n_bronze)

quarantined = flag_rows(bronze).filter(F.col("quarantine_reason").isNotNull())
reasons = {r["quarantine_reason"]: r["n"] for r in quarantined.groupBy("quarantine_reason").agg(F.count("*").alias("n")).collect()}
expected_reasons = {"bad_amount": 2, "unknown_type": 1, "bad_label": 1, "bad_step": 1, "null_balance": 1, "malformed_record": 2}
check("A2", "Cleaning", "Each bad row is quarantined with the right reason", dict(sorted(expected_reasons.items())), dict(sorted(reasons.items())))

silver_dirty = enrich(good_rows(bronze))
good_ids = sorted(r["nameOrig"] for r in silver_dirty.select("nameOrig").collect())
check("A3", "Cleaning", "Only the good rows reach Silver, and the exact duplicate is removed", ["C_GOOD1", "C_GOOD2"], good_ids)

n_quarantine, n_silver_d = quarantined.count(), silver_dirty.count()
n_dupes = good_rows(bronze).count() - n_silver_d
check("A4", "Cleaning", "Reconciliation: Bronze = Silver + quarantined + duplicates",
      n_bronze, n_silver_d + n_quarantine + n_dupes)
check("A5", "Cleaning", "Number of duplicates removed", 1, n_dupes)

t_rows = spark.createDataFrame([(1,), (24,), (25,), (48,), (49,)], ["step"])
got = [(r["step"], r["hour_of_day"], r["day"]) for r in add_time_columns(t_rows).orderBy("step").collect()]
check("A6", "Cleaning", "hour_of_day and day at the 24-step borders (step, hour, day)",
      [(1, 1, 1), (24, 0, 1), (25, 1, 2), (48, 0, 2), (49, 1, 3)], got)

# =====================================================================================================
# B. Window feature: only the previous 24 steps of the RECEIVING account, never the future
# =====================================================================================================
print("\n=== B) 24-STEP WINDOW FEATURE ===")
win_rows = [("D1", 1, 10.0), ("D1", 10, 20.0), ("D1", 25, 5.0), ("D1", 25, 7.0), ("D1", 30, 40.0), ("D2", 5, 100.0)]
win_df = spark.createDataFrame(win_rows, ["nameDest", "step", "amount"])
got = {(r["nameDest"], r["step"], r["amount"]): (r["dest_txn_count_24h"], r["dest_amount_sum_24h"])
       for r in add_window_features(win_df).collect()}
expected = {
    ("D1", 1, 10.0): (0, 0.0),        # nothing before step 1
    ("D1", 10, 20.0): (1, 10.0),      # sees step 1, not the future
    ("D1", 25, 5.0): (2, 30.0),       # steps 1..24: sees steps 1 and 10 (exactly 24 steps back is included)
    ("D1", 25, 7.0): (2, 30.0),       # same step: the two rows do not count each other
    ("D1", 30, 40.0): (3, 32.0),      # steps 6..29: step 1 has dropped out; sees step 10 and both step-25 rows
    ("D2", 5, 100.0): (0, 0.0),       # another account never leaks in
}
check("B1", "Window", "DataFrame window counts and sums, including both 24-step borders", expected, got)

win_df.createOrReplaceTempView("tiny_win")
sql_got = {(r["nameDest"], r["step"], r["amount"]): (r["c"], r["s"]) for r in spark.sql("""
    SELECT nameDest, step, amount,
           COUNT(*) OVER w AS c, COALESCE(SUM(amount) OVER w, 0.0) AS s
    FROM tiny_win
    WINDOW w AS (PARTITION BY nameDest ORDER BY step RANGE BETWEEN 24 PRECEDING AND 1 PRECEDING)
""").collect()}
check("B2", "Window", "The SQL window (script 07) gives the same answer as the DataFrame window", expected, sql_got)

# =====================================================================================================
# C. Chronological split
# =====================================================================================================
print("\n=== C) CHRONOLOGICAL SPLIT ===")
steps = [1, 500, 501, 620, 621, 743]
got = [(r["step"], r["split"]) for r in split_column(spark.createDataFrame([(s,) for s in steps], ["step"])).orderBy("step").collect()]
check("C1", "Split", "Steps at the borders go to the right split",
      [(1, "train"), (500, "train"), (501, "validation"), (620, "validation"), (621, "test"), (743, "test")], got)

# =====================================================================================================
# D. Fault cases
# =====================================================================================================
print("\n=== D) FAULT CASES ===")
try:
    spark.read.schema(SCHEMA).option("header", True).csv(os.path.join(tmp, "does_not_exist.csv")).count()
    outcome = "no error (silently read nothing)"
except AnalysisException:
    outcome = "AnalysisException"
check("D1", "Fault", "A missing input file stops with a clear error, not with an empty result", "AnalysisException", outcome)

header_only = os.path.join(tmp, "header_only.csv")
with open(header_only, "w") as f:
    f.write(HEADER + "\n")
b0 = read_bronze(header_only, os.path.join(tmp, "bronze_empty"))
n0, q0, s0 = b0.count(), flag_rows(b0).filter(F.col("quarantine_reason").isNotNull()).count(), enrich(good_rows(b0)).count()
check("D2", "Fault", "A file with only a header runs through and reconciles (Bronze, quarantine, Silver)", (0, 0, 0), (n0, q0, s0))

shutil.rmtree(tmp, ignore_errors=True)

# =====================================================================================================
# E. Real layers made by 10_medallion_benchmark.py
# =====================================================================================================
print("\n=== E) REAL LAYERS (Silver and Gold) ===")
SILVER, GOLD = f"{args.root}/silver", f"{args.root}/gold"
if not (os.path.exists(SILVER) and os.path.exists(GOLD)):
    for tid, name in [("E1", "Silver row count"), ("E2", "Gold rows equal Silver rows"), ("E3", "Reconciliation recorded by script 10"),
                      ("E4", "Silver values are valid"), ("E5", "Splits match split_summary.csv"),
                      ("E6", "Both classes in every split"), ("E7", "Splits are in time order"), ("E8", "Window features are not negative")]:
        skipped(tid, "Real data", name, f"{args.root} has no silver/gold yet: run 10_medallion_benchmark.py first")
else:
    silver, gold = spark.read.parquet(SILVER), spark.read.parquet(GOLD)
    s = silver.agg(F.count("*").alias("n"), F.sum("isFraud").alias("frauds"),
                   F.sum(F.when(F.col("amount") < 0, 1).otherwise(0)).alias("negative_amounts"),
                   F.sum(F.when(~F.col("type").isin(VALID_TYPES), 1).otherwise(0)).alias("bad_types")).first()
    n_silver, n_frauds = s["n"], s["frauds"]
    if args.expected_rows:
        check("E1", "Real data", "Silver row count equals the PaySim file (6,362,620 rows, all valid)", args.expected_rows, n_silver)
    else:
        skipped("E1", "Real data", "Silver row count", "skipped (--expected-rows 0)")
    if args.expected_frauds:
        check("E1b", "Real data", "Fraud rows in Silver equal the PaySim documentation (8,213)", args.expected_frauds, n_frauds)

    g = gold.groupBy("split").agg(F.count("*").alias("rows"), F.sum("isFraud").alias("frauds"),
                                  F.min("step").alias("first_step"), F.max("step").alias("last_step"),
                                  F.sum(F.when((F.col("dest_txn_count_24h") < 0) | (F.col("dest_amount_sum_24h") < 0), 1).otherwise(0)).alias("bad_window"))
    gi = {r["split"]: r for r in g.collect()}
    gold_rows = sum(r["rows"] for r in gi.values())
    check("E2", "Real data", "Gold rows equal Silver rows (nothing lost or doubled in Gold)", n_silver, gold_rows)

    rec_path = "results/baseline_benchmark_last.json"
    if os.path.exists(rec_path):
        rec = json.load(open(rec_path))["record"]
        parts = rec["rows_silver"] + rec["rows_quarantine"] + rec["rows_duplicates_removed"]
        check("E3", "Real data", "Bronze = Silver + quarantined + duplicates (numbers saved by script 10)", rec["rows_bronze"], parts)
    else:
        skipped("E3", "Real data", "Reconciliation recorded by script 10", f"{rec_path} not found")

    check("E4", "Real data", "No negative amounts and no unknown types in Silver", (0, 0), (s["negative_amounts"], s["bad_types"]))

    sp_path = "results/split_summary.csv"
    if os.path.exists(sp_path):
        with open(sp_path) as f:
            exp_split = {r["split"]: (int(r["rows"]), int(r["frauds"])) for r in csv.DictReader(f)}
        act_split = {k: (v["rows"], v["frauds"]) for k, v in gi.items()}
        check("E5", "Real data", "Rows and frauds per split equal results/split_summary.csv (script 03)",
              dict(sorted(exp_split.items())), dict(sorted(act_split.items())))
    else:
        skipped("E5", "Real data", "Splits match split_summary.csv", f"{sp_path} not found")

    both = {k: (v["frauds"] > 0 and v["frauds"] < v["rows"]) for k, v in gi.items()}
    check("E6", "Real data", "Every split contains both fraud and normal rows",
          {"train": True, "validation": True, "test": True}, dict(sorted(both.items())))

    order_ok = (gi["train"]["last_step"] <= TRAIN_END_STEP < gi["validation"]["first_step"]
                and gi["validation"]["last_step"] <= VAL_END_STEP < gi["test"]["first_step"])
    check("E7", "Real data", "Splits are in time order: train < validation < test, with no overlap", True, order_ok)
    check("E8", "Real data", "No negative 24-step window features in Gold", 0, sum(r["bad_window"] for r in gi.values()))

# --- Summary and result file -------------------------------------------------------------------------------
os.makedirs(args.out, exist_ok=True)
out_path = os.path.join(args.out, "pipeline_tests.csv")
with open(out_path, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["id", "group", "test", "expected", "actual", "status"])
    w.writerows(results)
n_pass = sum(r[5] == "PASS" for r in results)
n_fail = sum(r[5] == "FAIL" for r in results)
n_skip = sum(r[5] == "SKIPPED" for r in results)
print("\n=== SUMMARY ===")
for r in results:
    print(f"  {r[5]:<8} {r[0]:<4} {r[2]}")
print(f"\n  {n_pass} passed, {n_fail} failed, {n_skip} skipped   ->  saved {out_path}")

if args.hold > 0:
    print(f"Spark UI is open at http://localhost:4040 for {args.hold} seconds. Take your screenshots now.")
    import time
    time.sleep(args.hold)
spark.stop()
sys.exit(1 if n_fail else 0)
