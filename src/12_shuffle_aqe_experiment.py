"""
12_shuffle_aqe_experiment.py  -  Phase 3 optimization: shuffle partitions and Adaptive Query Execution (AQE).

Question
    The Gold step shuffles the whole Silver table to compute the 24-step window features (one group per receiving
    account). Spark cuts every shuffle into spark.sql.shuffle.partitions pieces (default 200). With only 2 to 4 cores,
    200 small tasks may cost more in scheduling than they gain. AQE can merge small pieces by itself. Which setting is
    fastest, and by how much?  (Hypothesis until measured. Spark 4 turns AQE on by default.)

What it does
    Runs the SAME Gold job (window features, chronological split, Parquet write with 8 round-robin partitions, the
    optimized Gold of Phase 2) under six settings, three times each, in a rotating order (so no setting is always
    first or last). One warm-up run is not recorded. For every run it records the wall-clock time and the shuffle,
    input and task numbers from Spark's own UI interface. Once per setting it also checks that the output holds
    exactly the Silver rows and that all settings produce identical data (a checksum).

Run from the project root (see README.md), reads the Silver layer made by 10_medallion_benchmark.py:
    spark-submit --master "local[4]" --driver-memory 5g src/12_shuffle_aqe_experiment.py
    optional: --repeats 3   --hold 300 (keep the Spark UI open at the end; add -p 4040:4040 to docker run)

Reads : data/processed/medallion/silver
Writes: results/shuffle_aqe_experiment.csv   (one row per run), results/shuffle_aqe_summary.csv (medians)
        the Gold output goes to /tmp inside the container only (not on your disk)

IMPORTANT: the Gold rules below are COPIED from 10_medallion_benchmark.py (gold(), round-robin mode). If you change
a rule there, change it here too. Script 15 checks that the real optimized Gold equals the baseline Gold.
"""
import argparse
import os
import shutil
import sys
import time
from datetime import datetime

from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p3_common as c                                   # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--silver", default="data/processed/medallion/silver")
parser.add_argument("--repeats", type=int, default=3)
parser.add_argument("--out", default="results")
parser.add_argument("--hold", type=int, default=0, help="seconds to keep the Spark UI open at the end")
args = parser.parse_args()

TRAIN_END_STEP, VAL_END_STEP = 500, 620
GOLD_PARTITIONS = 8
OUT_PATH = "/tmp/exp12_gold"                           # inside the container only
# (spark.sql.shuffle.partitions, AQE on?)   The first one is what Phase 2 used (Spark's defaults).
CONFIGS = [(200, True), (200, False), (64, False), (16, False), (8, False), (8, True)]

spark = SparkSession.builder.appName("PaySimShuffleAqeExperiment").getOrCreate()
sc = spark.sparkContext
sc.setLogLevel("ERROR")
CORES = sc.defaultParallelism
silver = spark.read.parquet(args.silver)
n_silver = silver.count()
print(f"\nSilver rows: {n_silver:,} | master {sc.master} | cores {CORES} | "
      f"driver memory {spark.conf.get('spark.driver.memory', '1g (default)')}")
print(f"Spark defaults found: shuffle partitions = {spark.conf.get('spark.sql.shuffle.partitions')}, "
      f"AQE = {spark.conf.get('spark.sql.adaptive.enabled')}")


def set_conf(parts, aqe):
    spark.conf.set("spark.sql.shuffle.partitions", str(parts))
    spark.conf.set("spark.sql.adaptive.enabled", "true" if aqe else "false")


def gold_job():
    w = Window.partitionBy("nameDest").orderBy("step").rangeBetween(-24, -1)
    g = (silver.withColumn("dest_txn_count_24h", F.count(F.lit(1)).over(w))
               .withColumn("dest_amount_sum_24h", F.coalesce(F.sum("amount").over(w), F.lit(0.0)))
               .withColumn("split", F.when(F.col("step") <= TRAIN_END_STEP, "train")
                                     .when(F.col("step") <= VAL_END_STEP, "validation").otherwise("test")))
    (g.repartition(GOLD_PARTITIONS).write.mode("overwrite").option("maxRecordsPerFile", 1_500_000)
      .partitionBy("split").parquet(OUT_PATH))


def check_output():
    """(rows, checksum) of the Gold output. The checksum adds the 64-bit hash of every row as a decimal, so it
    does not depend on row order and cannot overflow."""
    out = spark.read.parquet(OUT_PATH)
    cols = [x for x in out.columns]
    row = out.agg(F.count("*").alias("n"),
                  F.sum(F.xxhash64(*cols).cast("decimal(38,0)")).alias("h")).collect()[0]
    return row["n"], str(row["h"])


def label(parts, aqe):
    return f"{parts} partitions, AQE {'on' if aqe else 'off'}"


print("\nWarm-up run (not recorded) ...")
set_conf(*CONFIGS[0])
shutil.rmtree(OUT_PATH, ignore_errors=True)
gold_job()

run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
rows, checks = [], {}
for rep in range(args.repeats):
    order = CONFIGS[rep % len(CONFIGS):] + CONFIGS[:rep % len(CONFIGS)]          # rotate the order every repeat
    print(f"\n--- repeat {rep + 1} of {args.repeats} ---")
    for pos, (parts, aqe) in enumerate(order, start=1):
        set_conf(parts, aqe)
        _, info = c.measure(spark, gold_job)
        print(f"  {label(parts, aqe):<28} {info['seconds']:>7.1f} s | tasks {info['tasks']:>5} | "
              f"shuffle write {info['shuffle_write_mib']:>7} MiB | read {info['shuffle_read_mib']:>7} MiB")
        if (parts, aqe) not in checks:                                           # integrity check, not timed
            checks[(parts, aqe)] = check_output()
        rows.append({"run_id": run_id, "repeat": rep + 1, "position_in_repeat": pos, "shuffle_partitions": parts,
                     "aqe": "on" if aqe else "off", "cores": CORES, **info})

# restore Spark's own defaults
set_conf(CONFIGS[0][0], CONFIGS[0][1])
shutil.rmtree(OUT_PATH, ignore_errors=True)

print("\n=== INTEGRITY: every setting must write the same data ===")
reference = checks[CONFIGS[0]]
all_same = True
for cfg, (n, h) in checks.items():
    same = (n == n_silver) and ((n, h) == reference)
    all_same &= same
    print(f"  {label(*cfg):<28} rows={n:,} (Silver {n_silver:,})  checksum {'same as default' if same else 'DIFFERENT'}")
print("  all settings identical:", "YES" if all_same else "NO (investigate before using these timings)")

os.makedirs(args.out, exist_ok=True)
c.append_rows(os.path.join(args.out, "shuffle_aqe_experiment.csv"), rows)

print("\n=== SUMMARY (median of the repeats; range in brackets) ===")
print(f"  {'setting':<28}{'seconds':>10}{'range':>16}{'tasks':>8}{'shuffle write MiB':>19}")
summary = []
base_median = None
for cfg in CONFIGS:
    mine = [r for r in rows if r["shuffle_partitions"] == cfg[0] and r["aqe"] == ("on" if cfg[1] else "off")]
    med = c.median([r["seconds"] for r in mine])
    lo, hi = c.spread([r["seconds"] for r in mine])
    tasks = c.median([r["tasks"] for r in mine])
    sw = c.median([r["shuffle_write_mib"] for r in mine])
    base_median = med if base_median is None else base_median
    print(f"  {label(*cfg):<28}{med:>10.1f}{f'({lo:.1f} to {hi:.1f})':>16}{tasks:>8.0f}{sw:>19.1f}")
    summary.append({"run_id": run_id, "shuffle_partitions": cfg[0], "aqe": "on" if cfg[1] else "off",
                    "median_seconds": med, "min_seconds": lo, "max_seconds": hi,
                    "median_tasks": tasks, "median_shuffle_write_mib": sw,
                    "change_vs_default_pct": round(100 * (med - base_median) / base_median, 1),
                    "identical_output": all_same, "repeats": args.repeats, "cores": CORES})
c.append_rows(os.path.join(args.out, "shuffle_aqe_summary.csv"), summary)
print(f"\nSaved: {args.out}/shuffle_aqe_experiment.csv and {args.out}/shuffle_aqe_summary.csv")
print("Single laptop, local mode: these numbers describe THIS machine. Differences within the range are noise.")

c.hold_ui(spark, args.hold)
spark.stop()
