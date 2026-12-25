"""
13_join_pruning_cache_experiment.py  -  Phase 3 optimizations measured on the real layers:
    A  broadcast join      versus a shuffle (sort-merge) join
    B  partition pruning   (Silver is stored by 'type') versus a full scan of the unpartitioned Bronze copy
    C  caching             .cache() versus re-reading the table for each of five analytical queries

Every part runs its two variants N times (default 3) in alternating order, after one warm-up run that is not
recorded, and compares the results of the variants (they must be identical). For each run it records the
wall-clock time, the shuffle / task numbers and what the file scans read (files opened, their size, rows)
from Spark's own UI interface (the SQL tab shows the same). The physical plans
are saved so you can show them (PartitionFilters, BroadcastHashJoin, InMemoryTableScan ...).

Hypotheses (until measured):
    A  the broadcast join is faster because the big side is not shuffled (the small side is only 4,097 rows)
    B  the pruned scan opens fewer files and reads fewer rows, because only the folder type=CASH_OUT is opened
    C  caching helps only if the table is read several times AND reading Parquet is the slow part. Parquet is
       columnar and quick to read, so the gain may be small or even negative. We report what we measure.

Run from the project root (see README.md); it reads the layers made by 10_medallion_benchmark.py:
    spark-submit --master "local[4]" --driver-memory 5g src/13_join_pruning_cache_experiment.py
    optional: --repeats 3   --hold 300   (keep the Spark UI open at the end; add -p 4040:4040 to docker run)
    With --hold the cached table stays in memory, so the Storage tab of the Spark UI shows it.

Reads : data/processed/medallion/{bronze, silver, gold}
Writes: results/exp13_join_pruning_cache.csv (one row per run), results/exp13_summary.csv (medians),
        results/exp13_plans.txt (physical plans)
"""
import argparse
import io
import json
import os
import re
import sys
import time
from contextlib import redirect_stdout
from datetime import datetime

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p3_common as c                                   # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--root", default="data/processed/medallion")
parser.add_argument("--repeats", type=int, default=3)
parser.add_argument("--out", default="results")
parser.add_argument("--hold", type=int, default=0, help="seconds to keep the Spark UI open at the end")
args = parser.parse_args()

spark = SparkSession.builder.appName("PaySimJoinPruningCacheExperiment").getOrCreate()
sc = spark.sparkContext
sc.setLogLevel("ERROR")
CORES = sc.defaultParallelism
print(f"\nMaster {sc.master} | cores {CORES} | driver memory {spark.conf.get('spark.driver.memory', '1g (default)')} "
      f"| repeats {args.repeats}")

bronze = spark.read.parquet(f"{args.root}/bronze")
silver = spark.read.parquet(f"{args.root}/silver")
gold = spark.read.parquet(f"{args.root}/gold")
bronze.createOrReplaceTempView("bronze")
silver.createOrReplaceTempView("silver")

run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
rows, plans = [], []


def explain_text(df):
    buf = io.StringIO()
    with redirect_stdout(buf):
        df.explain()
    return buf.getvalue()


def record(part, variant, rep, pos, info, **details):
    rows.append({"run_id": run_id, "part": part, "variant": variant, "repeat": rep, "position_in_repeat": pos,
                 "cores": CORES, "seconds": info["seconds"], "scan_files": info["scan_files"],
                 "scan_mib": info["scan_mib"], "scan_rows": info["scan_rows"],
                 "shuffle_write_mib": info["shuffle_write_mib"], "shuffle_read_mib": info["shuffle_read_mib"],
                 "tasks": info["tasks"], "details": json.dumps(details)})


def order_for(rep, variants):
    return variants if rep % 2 == 0 else list(reversed(variants))      # alternate who goes first


# =========================================================================================================
# A. JOIN: shuffle (sort-merge) join versus broadcast join   (same query as S5 in 07_sql_analyses.py)
# =========================================================================================================
print("\n=== A) JOIN STRATEGY (fraud transfers joined to accounts that cash out) ===")
spark.sql("SELECT nameDest, step, isFraud FROM silver WHERE type = 'TRANSFER'").createOrReplaceTempView("transfers_v")
spark.sql("""SELECT nameOrig AS account, MAX(step) AS last_cashout_step
             FROM silver WHERE type = 'CASH_OUT' GROUP BY nameOrig""").createOrReplaceTempView("cashout_v")
spark.sql("SELECT nameDest, step FROM transfers_v WHERE isFraud = 1").createOrReplaceTempView("fraud_transfers_v")
n_small = spark.table("fraud_transfers_v").count()
n_big = spark.table("cashout_v").count()
print(f"  small side {n_small:,} rows (fraud transfers) | big side {n_big:,} rows (accounts with a cash-out)")
default_threshold = spark.conf.get("spark.sql.autoBroadcastJoinThreshold")


def join_query(hint):
    return f"""SELECT {hint} COUNT(*) AS matched FROM cashout_v c
               JOIN fraud_transfers_v f ON f.nameDest = c.account AND c.last_cashout_step >= f.step"""


def run_join(variant):
    if variant == "shuffle":
        spark.conf.set("spark.sql.autoBroadcastJoinThreshold", "-1")      # never broadcast on its own
        q = join_query("")
    else:
        spark.conf.set("spark.sql.autoBroadcastJoinThreshold", default_threshold)
        q = join_query("/*+ BROADCAST(f) */")
    df = spark.sql(q)
    matched, info = c.measure(spark, lambda: df.collect()[0]["matched"])
    plan = explain_text(df)
    strategy = ("BroadcastHashJoin" if "BroadcastHashJoin" in plan
                else "SortMergeJoin" if "SortMergeJoin" in plan else "other")
    return matched, info, strategy, plan


for v in ("shuffle", "broadcast"):                      # warm-up, not recorded
    run_join(v)
matches = {}
for rep in range(args.repeats):
    for pos, v in enumerate(order_for(rep, ["shuffle", "broadcast"]), start=1):
        matched, info, strategy, plan = run_join(v)
        matches.setdefault(v, set()).add(matched)
        record("A_join", v, rep + 1, pos, info, strategy=strategy, matched=matched)
        print(f"  repeat {rep + 1} {v:<10} {strategy:<18} matched {matched:,}  {info['seconds']:>7.2f} s | "
              f"shuffle write {info['shuffle_write_mib']} MiB | tasks {info['tasks']}")
        if rep == 0:
            plans.append(f"=== A) join, variant: {v} ===\n{plan}")
spark.conf.set("spark.sql.autoBroadcastJoinThreshold", default_threshold)
same_join = len(matches["shuffle"] | matches["broadcast"]) == 1
print("  both strategies give the same result:", "YES" if same_join else "NO (investigate)")

# =========================================================================================================
# B. PARTITION PRUNING: Silver (folders per type) versus the unpartitioned Bronze copy
# =========================================================================================================
print("\n=== B) PARTITION PRUNING (all CASH_OUT rows, summed per step) ===")
PRUNE_SQL = "SELECT step, SUM(amount) AS total, SUM(isFraud) AS frauds FROM {src} WHERE type = 'CASH_OUT' GROUP BY step"


def run_prune(variant):
    src = "silver" if variant == "pruned_silver" else "bronze"
    df = spark.sql(PRUNE_SQL.format(src=src))
    res, info = c.measure(spark, lambda: {r["step"]: (r["total"], r["frauds"]) for r in df.collect()})
    return res, info, explain_text(df)


def same_result(a, b):
    if a.keys() != b.keys():
        return False
    return all(a[k][1] == b[k][1] and abs(a[k][0] - b[k][0]) <= 1e-6 * max(1.0, abs(a[k][0])) for k in a)


for v in ("pruned_silver", "full_scan_bronze"):          # warm-up, not recorded
    run_prune(v)
results_b = {}
for rep in range(args.repeats):
    for pos, v in enumerate(order_for(rep, ["pruned_silver", "full_scan_bronze"]), start=1):
        res, info, plan = run_prune(v)
        results_b[v] = res
        record("B_pruning", v, rep + 1, pos, info, steps=len(res))
        print(f"  repeat {rep + 1} {v:<18} {info['seconds']:>7.2f} s | scan: {info['scan_files']} file(s), {info['scan_mib']} MiB, {info['scan_rows']:,} rows | "
              f"tasks {info['tasks']}")
        if rep == 0:
            plans.append(f"=== B) pruning, variant: {v} ===\n{plan}")
            # the filters sit at the END of the long FileScan line, so pull them out with a pattern
            found = re.findall(r"(?:PartitionFilters|PushedFilters): \[[^\]]*\]", plan)
            for ln in found[:2]:
                print("      " + ln[:200])
same_prune = same_result(results_b["pruned_silver"], results_b["full_scan_bronze"])
print("  both queries give the same result:", "YES" if same_prune else "NO (investigate)")

# =========================================================================================================
# C. CACHING: five analytical queries on the Gold training table, with and without .cache()
# =========================================================================================================
print("\n=== C) CACHING (five queries on the Gold training split) ===")


def base():
    return (gold.filter(F.col("split") == "train")
                .select("step", "type", "amount", "isFraud", "nameDest", "dest_txn_count_24h"))


QUERIES = [
    ("q1 count and fraud sum", lambda d: d.agg(F.count("*"), F.sum("isFraud")).collect()),
    ("q2 by type", lambda d: d.groupBy("type").agg(F.count("*"), F.sum("isFraud"), F.avg("amount")).collect()),
    ("q3 by day", lambda d: d.groupBy((F.floor((F.col("step") - 1) / 24) + 1).alias("day"))
                              .agg(F.count("*"), F.sum("amount")).collect()),
    ("q4 means by label", lambda d: d.groupBy("isFraud").agg(F.avg("dest_txn_count_24h"), F.avg("amount")).collect()),
    ("q5 busiest receivers", lambda d: d.groupBy("nameDest").count().orderBy(F.desc("count"), "nameDest").limit(10).collect()),
]
kept_cached = None


def run_five(variant, keep_cache):
    global kept_cached
    d = base().cache() if variant == "cache" else base()
    per_query, answers = {}, []

    def work():
        for name, q in QUERIES:
            t0 = time.time()
            answers.append(q(d))
            per_query[name] = round(time.time() - t0, 3)

    _, info = c.measure(spark, work)
    stored = c.storage_info(spark) if variant == "cache" else []
    if variant == "cache":
        if keep_cache:
            kept_cached = d                              # stays in memory for the Storage tab screenshot
        else:
            d.unpersist(blocking=True)
    return info, per_query, stored, answers


print(f"  training rows: {base().count():,} (warm-up read, not recorded)")
answers_by_variant = {}
for rep in range(args.repeats):
    for pos, v in enumerate(order_for(rep, ["no_cache", "cache"]), start=1):
        last = rep == args.repeats - 1
        info, per_query, stored, answers = run_five(v, keep_cache=(v == "cache" and last and args.hold > 0))
        answers_by_variant[v] = answers
        extra = {"per_query_seconds": per_query}
        if stored:
            extra["cached_memory_mib"] = stored[0]["memory_mib"]
            extra["cached_disk_mib"] = stored[0]["disk_mib"]
        record("C_cache", v, rep + 1, pos, info, **extra)
        shown = f" | cached size {stored[0]['memory_mib']} MiB" if stored else ""
        print(f"  repeat {rep + 1} {v:<9} five queries {info['seconds']:>7.2f} s "
              f"(q1 {per_query['q1 count and fraud sum']:.2f} s, the other four {sum(per_query.values()) - per_query['q1 count and fraud sum']:.2f} s)"
              f" | parquet scans: {info['scan_files']} file(s), {info['scan_mib']} MiB{shown}")


def same_answers(a, b):
    """Compare the answers of the five queries. Row order is ignored (Spark may return groups in any order);
    numbers must agree to a relative 1e-9 (sums of decimals can differ in the last digits when added in another order)."""
    import math
    if len(a) != len(b):
        return False
    for qa, qb in zip(a, b):
        ka = sorted(qa, key=lambda r: str(r[0]))
        kb = sorted(qb, key=lambda r: str(r[0]))
        if len(ka) != len(kb):
            return False
        for ra, rb in zip(ka, kb):
            for x, y in zip(ra, rb):
                if isinstance(x, float) or isinstance(y, float):
                    if not math.isclose(x, y, rel_tol=1e-9, abs_tol=1e-6):
                        return False
                elif x != y:
                    return False
    return True


same_cache = same_answers(answers_by_variant["no_cache"], answers_by_variant["cache"])
print("  both variants give the same answers:", "YES" if same_cache else "NO (investigate)")

# =========================================================================================================
# Summary and files
# =========================================================================================================
os.makedirs(args.out, exist_ok=True)
c.append_rows(os.path.join(args.out, "exp13_join_pruning_cache.csv"), rows)
with open(os.path.join(args.out, "exp13_plans.txt"), "w") as f:
    f.write("\n\n".join(plans))

print("\n=== SUMMARY (median seconds of the repeats; range in brackets) ===")
pairs = [("A_join", "shuffle", "broadcast", "broadcast join vs shuffle join"),
         ("B_pruning", "full_scan_bronze", "pruned_silver", "pruned scan vs full scan"),
         ("C_cache", "no_cache", "cache", "cache vs no cache (five queries)")]
summary = []
for part, slow, fast, text in pairs:
    stats = {}
    for v in (slow, fast):
        mine = [r for r in rows if r["part"] == part and r["variant"] == v]
        lo, hi = c.spread([r["seconds"] for r in mine])
        stats[v] = {"median": c.median([r["seconds"] for r in mine]), "lo": lo, "hi": hi,
                    "scan_files": c.median([r["scan_files"] for r in mine]),
                    "scan_mib": c.median([r["scan_mib"] for r in mine]),
                    "scan_rows": c.median([r["scan_rows"] for r in mine]),
                    "shuffle_write": c.median([r["shuffle_write_mib"] for r in mine]),
                    "tasks": c.median([r["tasks"] for r in mine])}
    change = 100 * (stats[fast]["median"] - stats[slow]["median"]) / stats[slow]["median"]
    print(f"  {text}")
    for v in (slow, fast):
        s = stats[v]
        print(f"      {v:<18} {s['median']:>8.2f} s ({s['lo']:.2f} to {s['hi']:.2f}) | files read {s['scan_files']:.0f} ({s['scan_mib']} MiB) | "
              f"shuffle write {s['shuffle_write']} MiB | tasks {s['tasks']:.0f}")
    print(f"      change for '{fast}' compared with '{slow}': {change:+.1f}%")
    for v in (slow, fast):
        s = stats[v]
        summary.append({"run_id": run_id, "part": part, "variant": v, "median_seconds": s["median"],
                        "min_seconds": s["lo"], "max_seconds": s["hi"], "median_scan_files": s["scan_files"],
                        "median_scan_mib": s["scan_mib"], "median_scan_rows": s["scan_rows"],
                        "median_shuffle_write_mib": s["shuffle_write"], "median_tasks": s["tasks"],
                        "change_vs_reference_pct": 0.0 if v == slow else round(change, 1),
                        "same_result": {"A_join": same_join, "B_pruning": same_prune, "C_cache": same_cache}[part],
                        "repeats": args.repeats, "cores": CORES})
c.append_rows(os.path.join(args.out, "exp13_summary.csv"), summary)
print(f"\nSaved: {args.out}/exp13_join_pruning_cache.csv, exp13_summary.csv and exp13_plans.txt")
print("Single laptop, local mode: differences inside the range are noise.")

c.hold_ui(spark, args.hold)
if kept_cached is not None:
    kept_cached.unpersist()
spark.stop()
