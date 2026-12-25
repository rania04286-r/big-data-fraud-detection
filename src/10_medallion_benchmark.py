"""
10_medallion_benchmark.py  -  Bronze -> Silver -> Gold pipeline that MEASURES itself.

Purpose: produce real numbers (throughput, file sizes, skew, shuffle/spill, speed-up) for the project
proposal and for Phase 3, instead of guessing them.

Run from the project root (see the README / chat for the full docker command), e.g.:
    spark-submit --master "local[4]" --driver-memory 5g src/10_medallion_benchmark.py

Run it once for each core count you want to compare (local[1], local[2], local[4]).
Every run appends ONE row to results/baseline_benchmark.csv and saves details in
results/baseline_benchmark_last.json.

Reads : data/raw/PS_20174392719_1491204439457_log.csv
Writes: data/processed/medallion/{bronze, quarantine, silver, gold, gold_fraud_by_type_day}

Phase 2 experiment (optional second argument), the "Gold partitioning fix" from the Phase 1 proposal:
    spark-submit --master "local[4]" --driver-memory 5g src/10_medallion_benchmark.py <csv path> roundrobin
The default mode "split" is the baseline (repartition by the 3-valued column split). The mode "roundrobin"
repartitions Gold into 8 equal partitions before writing. It writes to its OWN folder
(data/processed/medallion_roundrobin) and its OWN log (results/gold_experiment.csv), so the baseline layers
and results/baseline_benchmark.csv are never touched.

Phase 3 experiment (optional third argument), scalability on a fraction of the data:
    spark-submit --master "local[4]" --driver-memory 5g src/10_medallion_benchmark.py <csv path> <mode> 0.25
The third argument is a number above 0 and below 1. The raw input is sampled with a fixed seed (42) before Bronze,
so the same rows are chosen every time. A fraction run writes to its OWN folder
(data/processed/medallion_scale_<mode>_<percent>) and its OWN log (results/scalability_experiment.csv). Without the
third argument (or with 1) the script behaves exactly as in Phase 2.
"""
import csv
import json
import os
import sys
import time
import urllib.request
from datetime import datetime

from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F
from pyspark.sql.types import StructType, StructField, IntegerType, DoubleType, StringType

CSV_PATH = sys.argv[1] if len(sys.argv) > 1 else "data/raw/PS_20174392719_1491204439457_log.csv"
GOLD_MODE = sys.argv[2] if len(sys.argv) > 2 else "split"   # "split" = baseline, "roundrobin" = Phase 2 experiment
if GOLD_MODE not in ("split", "roundrobin"):
    raise SystemExit("Second argument must be 'split' (baseline) or 'roundrobin' (experiment).")
FRACTION = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0   # Phase 3: share of the input rows (scalability test)
if not 0 < FRACTION <= 1:
    raise SystemExit("Third argument must be a number above 0 and at most 1 (for example 0.25).")
GOLD_RR_PARTITIONS = 8                                      # same number as SKEW_PARTITIONS, fixed for every core count
ROOT = "data/processed/medallion" if GOLD_MODE == "split" else "data/processed/medallion_roundrobin"
if FRACTION < 1.0:
    ROOT = f"data/processed/medallion_scale_{GOLD_MODE}_{round(FRACTION * 100)}"
BRONZE, QUARANTINE, SILVER = f"{ROOT}/bronze", f"{ROOT}/quarantine", f"{ROOT}/silver"
GOLD, GOLD_AGG = f"{ROOT}/gold", f"{ROOT}/gold_fraud_by_type_day"
NAIVE_SILVER = "/tmp/silver_naive_experiment"     # lives inside the container only, not on your disk
if GOLD_MODE == "split":
    LOG_CSV, LOG_JSON = "results/baseline_benchmark.csv", "results/baseline_benchmark_last.json"
else:
    LOG_CSV, LOG_JSON = "results/gold_experiment.csv", "results/gold_experiment_last.json"
if FRACTION < 1.0:
    LOG_CSV, LOG_JSON = "results/scalability_experiment.csv", "results/scalability_experiment_last.json"
SPLIT_CSV = "results/split_summary.csv"

TRAIN_END_STEP, VAL_END_STEP = 500, 620           # same chronological split as 03_prepare_features.py
SKEW_PARTITIONS = 8
VALID_TYPES = ["PAYMENT", "TRANSFER", "CASH_OUT", "CASH_IN", "DEBIT"]
BUSINESS_COLS = ["step", "type", "amount", "nameOrig", "oldbalanceOrg", "newbalanceOrig",
                 "nameDest", "oldbalanceDest", "newbalanceDest", "isFraud", "isFlaggedFraud"]

spark = SparkSession.builder.appName("PaySimMedallionBenchmark").getOrCreate()
sc = spark.sparkContext
sc.setLogLevel("ERROR")
CORES = sc.defaultParallelism                      # = N for --master local[N]
SHUFFLE_PARTS = spark.conf.get("spark.sql.shuffle.partitions")
print(f"\nGold mode: {GOLD_MODE}" + ("" if GOLD_MODE == "split" else f" ({GOLD_RR_PARTITIONS} round-robin partitions) -> {ROOT}"))
if FRACTION < 1.0:
    print(f"Scalability run: {FRACTION:.0%} of the input rows (seed 42) -> {ROOT}")
print(f"Master: {sc.master} | cores: {CORES} | shuffle partitions: {SHUFFLE_PARTS} | "
      f"driver memory: {spark.conf.get('spark.driver.memory', '1g (default)')}")


# ---------------------------------------------------------------------------------------------------
# Measuring helpers
# ---------------------------------------------------------------------------------------------------
def ui_totals():
    """Add up shuffle / spill / input / output bytes of all finished stages, read from Spark's own
    web-UI REST API (the same numbers you see in the Spark UI). Returns None if unavailable."""
    try:
        port = sc.uiWebUrl.rsplit(":", 1)[1]
        base = f"http://127.0.0.1:{port}/api/v1/applications"
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))   # never use a proxy
        app_id = json.load(opener.open(base, timeout=10))[0]["id"]
        stages = json.load(opener.open(f"{base}/{app_id}/stages?status=complete", timeout=30))
        keys = ["shuffleReadBytes", "shuffleWriteBytes", "memoryBytesSpilled", "diskBytesSpilled",
                "inputBytes", "outputBytes"]
        return {k: sum(s.get(k, 0) for s in stages) for k in keys}
    except Exception:
        return None


stage_metrics = {}


def timed(label, fn):
    """Run fn(), measure wall-clock time and the change in shuffle/spill bytes."""
    before = ui_totals()
    t0 = time.time()
    result = fn()
    seconds = time.time() - t0
    time.sleep(1)                                   # let the UI statistics catch up
    after = ui_totals()
    delta = {k: after[k] - before[k] for k in after} if before and after else None
    stage_metrics[label] = {"seconds": round(seconds, 2), "ui": delta}
    extra = ""
    if delta:
        extra = (f" | shuffle write {delta['shuffleWriteBytes'] / 2**20:,.0f} MiB, "
                 f"read {delta['shuffleReadBytes'] / 2**20:,.0f} MiB, "
                 f"disk spill {delta['diskBytesSpilled'] / 2**20:,.0f} MiB")
    print(f"  [{label}] {seconds:.1f} s{extra}")
    return result


def footprint(path):
    """(number of Parquet files, total bytes) below a folder."""
    files = nbytes = 0
    for folder, _, names in os.walk(path):
        for name in names:
            if name.endswith(".parquet"):
                files += 1
                nbytes += os.path.getsize(os.path.join(folder, name))
    return files, nbytes


def mib(n):
    """Human-readable size (KiB for tiny values so small files do not show as 0.0 MiB)."""
    return f"{n / 2**20:,.1f} MiB" if n >= 2**20 else f"{n / 2**10:,.1f} KiB"


# ---------------------------------------------------------------------------------------------------
# 1. BRONZE: raw ingestion with an explicit schema; malformed rows are kept, not lost
# ---------------------------------------------------------------------------------------------------
schema = StructType([
    StructField("step", IntegerType(), True), StructField("type", StringType(), True),
    StructField("amount", DoubleType(), True), StructField("nameOrig", StringType(), True),
    StructField("oldbalanceOrg", DoubleType(), True), StructField("newbalanceOrig", DoubleType(), True),
    StructField("nameDest", StringType(), True), StructField("oldbalanceDest", DoubleType(), True),
    StructField("newbalanceDest", DoubleType(), True), StructField("isFraud", IntegerType(), True),
    StructField("isFlaggedFraud", IntegerType(), True),
    # mode=PERMISSIVE puts the raw text of any line that does not fit the schema into this column
    StructField("_corrupt_record", StringType(), True),
])


def bronze():
    raw = (spark.read.schema(schema).option("header", True).option("mode", "PERMISSIVE")
           .option("columnNameOfCorruptRecord", "_corrupt_record").csv(CSV_PATH))
    if FRACTION < 1.0:
        raw = raw.sample(withReplacement=False, fraction=FRACTION, seed=42)    # Phase 3 scalability test
    raw.withColumn("_ingest_ts", F.current_timestamp()).write.mode("overwrite").parquet(BRONZE)


print("\n=== 1) BRONZE (CSV -> Parquet) ===")
timed("1_bronze", bronze)
n_bronze = spark.read.parquet(BRONZE).count()
print(f"  rows in Bronze: {n_bronze:,}")


# ---------------------------------------------------------------------------------------------------
# 2. SILVER: validate, quarantine bad rows, remove duplicates, add columns, write tuned Parquet
# ---------------------------------------------------------------------------------------------------
def flag_rows(b):
    """Adds 'quarantine_reason' (NULL = row is good)."""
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


def enrich(d):
    return (d.dropDuplicates()                                           # wide step: needs a shuffle
             .withColumn("hour_of_day", F.col("step") % 24)
             .withColumn("day", (F.floor((F.col("step") - 1) / 24) + 1).cast("int")))


def silver():
    b = spark.read.parquet(BRONZE)
    (flag_rows(b).filter(F.col("quarantine_reason").isNotNull())
        .select("quarantine_reason", "_corrupt_record", *BUSINESS_COLS)
        .write.mode("overwrite").parquet(QUARANTINE))
    # Tuned write: one shuffle group per 'type' and a cap on rows per file -> few, reasonably big files.
    (enrich(good_rows(b)).repartition("type")
        .write.mode("overwrite").option("maxRecordsPerFile", 1_000_000).partitionBy("type").parquet(SILVER))


print("\n=== 2) SILVER (validate, quarantine, deduplicate, partition by type) ===")
timed("2_silver", silver)
n_quarantine = spark.read.parquet(QUARANTINE).count()
n_silver = spark.read.parquet(SILVER).count()
n_good = good_rows(spark.read.parquet(BRONZE)).count()        # counted independently from Bronze
n_dupes = n_good - n_silver
print(f"  Bronze {n_bronze:,} = Silver {n_silver:,} + quarantined {n_quarantine:,} + duplicates removed {n_dupes:,}")
reconciled = (n_bronze == n_silver + n_quarantine + n_dupes) and n_dupes >= 0
print("  reconciliation:", "OK - every input row is accounted for" if reconciled else "MISMATCH")
if n_quarantine:
    print("  quarantine reasons:")
    spark.read.parquet(QUARANTINE).groupBy("quarantine_reason").count().show(truncate=False)


def silver_naive():
    """Small-file experiment: the SAME data written the naive way (no tuning, adaptive execution off)."""
    aqe = spark.conf.get("spark.sql.adaptive.enabled")
    spark.conf.set("spark.sql.adaptive.enabled", "false")
    try:
        (enrich(good_rows(spark.read.parquet(BRONZE)))
            .write.mode("overwrite").partitionBy("type").parquet(NAIVE_SILVER))
    finally:
        spark.conf.set("spark.sql.adaptive.enabled", aqe)


print("\n  Small-file experiment (naive write: AQE off, default shuffle partitions, partitionBy only)")
timed("2b_silver_naive_experiment", silver_naive)


# ---------------------------------------------------------------------------------------------------
# 3. GOLD: window features, chronological split, Spark SQL aggregate
# ---------------------------------------------------------------------------------------------------
AGG_SQL = """
    SELECT type, day,
           COUNT(*)                                   AS transactions,
           SUM(isFraud)                               AS frauds,
           ROUND(100.0 * SUM(isFraud) / COUNT(*), 4)  AS fraud_pct,
           ROUND(SUM(amount), 2)                      AS total_amount
    FROM silver
    GROUP BY type, day
    ORDER BY day, type
"""


def gold():
    s = spark.read.parquet(SILVER)
    # Strictly PREVIOUS 24 simulated hours of activity on the receiving account (never the current row
    # or the future), so these features are safe to use for prediction.
    w = Window.partitionBy("nameDest").orderBy("step").rangeBetween(-24, -1)
    g = (s.withColumn("dest_txn_count_24h", F.count(F.lit(1)).over(w))
          .withColumn("dest_amount_sum_24h", F.coalesce(F.sum("amount").over(w), F.lit(0.0)))
          .withColumn("split", F.when(F.col("step") <= TRAIN_END_STEP, "train")
                                .when(F.col("step") <= VAL_END_STEP, "validation").otherwise("test")))
    # Baseline: hash-partition by the 3-valued column 'split' (about 95 percent of the rows are 'train', so one
    # task gets most of the work). Experiment: 8 equal round-robin partitions.
    to_write = g.repartition("split") if GOLD_MODE == "split" else g.repartition(GOLD_RR_PARTITIONS)
    (to_write.write.mode("overwrite").option("maxRecordsPerFile", 1_500_000)
      .partitionBy("split").parquet(GOLD))
    s.createOrReplaceTempView("silver")
    spark.sql(AGG_SQL).coalesce(1).write.mode("overwrite").parquet(GOLD_AGG)


print("\n=== 3) GOLD (window features, chronological split, SQL aggregate) ===")
timed("3_gold", gold)
gold_df = spark.read.parquet(GOLD)
n_gold = gold_df.count()
print(f"  rows in Gold: {n_gold:,} (must equal Silver: {'OK' if n_gold == n_silver else 'MISMATCH'})")
split_rows = {r["split"]: (r["n"], r["frauds"]) for r in
              gold_df.groupBy("split").agg(F.count("*").alias("n"), F.sum("isFraud").alias("frauds")).collect()}
for name in ("train", "validation", "test"):
    n, fr = split_rows.get(name, (0, 0))
    print(f"    {name:<10} rows={n:>9,}  frauds={fr:>6,}")
if FRACTION == 1.0 and os.path.exists(SPLIT_CSV):
    with open(SPLIT_CSV) as f:
        expected = {r["split"]: (int(r["rows"]), int(r["frauds"])) for r in csv.DictReader(f)}
    same = all(split_rows.get(k) == v for k, v in expected.items())
    print("  matches results/split_summary.csv from 03_prepare_features.py:", "YES" if same else "NO (check duplicates/quarantine)")

# ---------------------------------------------------------------------------------------------------
# 4. Partition balance (skew) for different ways of splitting the Silver data
# ---------------------------------------------------------------------------------------------------
print(f"\n=== 4) PARTITION SKEW ({SKEW_PARTITIONS} partitions) ===")
silver_df = spark.read.parquet(SILVER)
experiments = [
    ("as stored in Silver files", silver_df),
    (f"repartition({SKEW_PARTITIONS})  round-robin", silver_df.repartition(SKEW_PARTITIONS)),
    (f"repartition({SKEW_PARTITIONS}, type)", silver_df.repartition(SKEW_PARTITIONS, "type")),
    (f"repartition({SKEW_PARTITIONS}, step)", silver_df.repartition(SKEW_PARTITIONS, "step")),
    (f"repartition({SKEW_PARTITIONS}, nameDest)", silver_df.repartition(SKEW_PARTITIONS, "nameDest")),
]
skew_rows = []
for label, d in experiments:
    n_parts = d.rdd.getNumPartitions()
    counts = {r["pid"]: r["n"] for r in
              d.groupBy(F.spark_partition_id().alias("pid")).agg(F.count(F.lit(1)).alias("n")).collect()}
    sizes = [counts.get(i, 0) for i in range(n_parts)]
    mean = sum(sizes) / n_parts
    ratio = max(sizes) / mean
    skew_rows.append({"strategy": label, "partitions": n_parts, "max_rows": max(sizes),
                      "mean_rows": round(mean), "skew_ratio_max_over_mean": round(ratio, 2)})
print(f"  {'strategy':<34}{'partitions':>11}{'max rows':>12}{'mean rows':>12}{'max/mean':>10}")
for r in skew_rows:
    print(f"  {r['strategy']:<34}{r['partitions']:>11}{r['max_rows']:>12,}{r['mean_rows']:>12,}{r['skew_ratio_max_over_mean']:>10.2f}")

# ---------------------------------------------------------------------------------------------------
# 5. Summary and log
# ---------------------------------------------------------------------------------------------------
csv_bytes = os.path.getsize(CSV_PATH)
fp = {name: footprint(path) for name, path in
      [("bronze", BRONZE), ("quarantine", QUARANTINE), ("silver", SILVER), ("gold", GOLD),
       ("silver_naive", NAIVE_SILVER)]}
t_b, t_s, t_g = (stage_metrics[k]["seconds"] for k in ("1_bronze", "2_silver", "3_gold"))
t_e2e = t_b + t_s + t_g


def ui_sum(key, labels=("1_bronze", "2_silver", "3_gold")):
    vals = [stage_metrics[l]["ui"][key] for l in labels if stage_metrics[l]["ui"]]
    return sum(vals) if len(vals) == len(labels) else None


print("\n=== 5) SUMMARY ===")
print(f"  Bronze ingestion : {t_b:.1f} s  ->  {n_bronze / t_b:,.0f} records/s")
print(f"  Silver           : {t_s:.1f} s")
print(f"  Gold             : {t_g:.1f} s")
print(f"  End to end       : {t_e2e:.1f} s  ->  {n_bronze / t_e2e:,.0f} records/s")
print(f"  Storage          : CSV {mib(csv_bytes)} | Bronze {mib(fp['bronze'][1])} | "
      f"Silver {mib(fp['silver'][1])} | Gold {mib(fp['gold'][1])}")
print(f"  Parquet files    : Bronze {fp['bronze'][0]} | Silver tuned {fp['silver'][0]} | "
      f"Silver naive {fp['silver_naive'][0]} (avg {mib(fp['silver_naive'][1] / max(fp['silver_naive'][0], 1))} each) | Gold {fp['gold'][0]}")
shuffle_w, shuffle_r = ui_sum("shuffleWriteBytes"), ui_sum("shuffleReadBytes")
spill_d, spill_m = ui_sum("diskBytesSpilled"), ui_sum("memoryBytesSpilled")
if shuffle_w is not None:
    print(f"  Pipeline shuffle : write {mib(shuffle_w)} | read {mib(shuffle_r)} | "
          f"spill to disk {mib(spill_d)} (in-memory size {mib(spill_m)})")

record = {
    "timestamp": datetime.now().isoformat(timespec="seconds"), "master": sc.master, "cores": CORES,
    "shuffle_partitions": SHUFFLE_PARTS, "driver_memory": spark.conf.get("spark.driver.memory", "1g"),
    "rows_bronze": n_bronze, "rows_silver": n_silver, "rows_quarantine": n_quarantine,
    "rows_duplicates_removed": n_dupes, "reconciled": reconciled,
    "t_bronze_s": t_b, "t_silver_s": t_s, "t_gold_s": t_g, "t_e2e_s": round(t_e2e, 2),
    "bronze_records_per_s": round(n_bronze / t_b), "e2e_records_per_s": round(n_bronze / t_e2e),
    "csv_bytes": csv_bytes, "bronze_bytes": fp["bronze"][1], "silver_bytes": fp["silver"][1], "gold_bytes": fp["gold"][1],
    "bronze_files": fp["bronze"][0], "silver_files": fp["silver"][0], "silver_naive_files": fp["silver_naive"][0],
    "silver_naive_bytes": fp["silver_naive"][1], "gold_files": fp["gold"][0],
    "pipeline_shuffle_write_bytes": shuffle_w, "pipeline_shuffle_read_bytes": shuffle_r,
    "pipeline_disk_spill_bytes": spill_d, "pipeline_memory_spilled_bytes": spill_m,
}
if GOLD_MODE != "split" or FRACTION < 1.0:
    record["gold_mode"] = GOLD_MODE                 # only in the experiment logs, so the baseline header is unchanged
    record["gold_partitions"] = GOLD_RR_PARTITIONS if GOLD_MODE == "roundrobin" else None
if FRACTION < 1.0:
    record["fraction"] = FRACTION
    record["input_rows_sampled"] = n_bronze
for r in skew_rows:
    key = "skew_" + "".join(c if c.isalnum() else "_" for c in r["strategy"]).strip("_")
    record[key] = r["skew_ratio_max_over_mean"]

os.makedirs("results", exist_ok=True)
new_file = not os.path.exists(LOG_CSV)
if not new_file:                                   # keep one consistent header even if columns change
    with open(LOG_CSV) as f:
        old_header = next(csv.reader(f), [])
    if old_header != list(record.keys()):
        os.replace(LOG_CSV, LOG_CSV.replace(".csv", f"_old_{datetime.now():%H%M%S}.csv"))
        new_file = True
with open(LOG_CSV, "a", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(record.keys()))
    if new_file:
        w.writeheader()
    w.writerow(record)
with open(LOG_JSON, "w") as f:
    json.dump({"record": record, "stage_metrics": stage_metrics, "skew_table": skew_rows}, f, indent=2)
print(f"\nSaved: {LOG_CSV} (one row added) and {LOG_JSON}")

spark.stop()
