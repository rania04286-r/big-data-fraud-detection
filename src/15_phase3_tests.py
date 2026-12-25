"""
15_phase3_tests.py  -  Phase 3: end-to-end tests of the OPTIMIZED pipeline (expected vs actual).

It adds to the 20 Phase 2 tests of 11_pipeline_tests.py. Those stay valid; run both for the full picture.
Writes: results/phase3_tests.csv   (id, group, test, expected, actual, status)

Run from the project root (see README.md), e.g.:
    spark-submit --master "local[2]" --driver-memory 5g src/15_phase3_tests.py
    optional: --hold 120  (keep the Spark UI open at the end; add -p 4040:4040 to docker run)

Groups
    F  Optimization changes speed, not results   baseline Gold versus round-robin Gold: same rows, same content
                                                 (a checksum of every row), same rows per split
    G  Benchmark logs are trustworthy            every run reconciled, stage times add up, the repeated runs exist,
                                                 the scalability runs sampled the intended share of the rows
    H  ML output validation                      the Spark-side threshold equals the frozen one, the test scores use
                                                 the frozen thresholds, the numbers add up to the split sizes
    I  Distributed execution (static check)      no pandas, no toPandas(), no Python UDFs in the code; collect() calls
                                                 are counted per script
    J  Storage and partitioning                  Parquet only, partition folders as designed, storage footprint

A test is SKIPPED (not failed) when the file or layer it needs does not exist yet.
"""
import argparse
import csv
import glob
import json
import os
import re
import sys

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

parser = argparse.ArgumentParser()
parser.add_argument("--root", default="data/processed/medallion", help="baseline layers (Gold mode split)")
parser.add_argument("--rr-root", default="data/processed/medallion_roundrobin", help="optimized layers (round-robin Gold)")
parser.add_argument("--src", default="src")
parser.add_argument("--out", default="results")
parser.add_argument("--expected-rows", type=int, default=6_362_620, help="rows of the full PaySim file")
parser.add_argument("--hold", type=int, default=0)
args = parser.parse_args()

VALID_TYPES = {"PAYMENT", "TRANSFER", "CASH_OUT", "CASH_IN", "DEBIT"}
results = []


def add(test_id, group, name, expected, actual, status):
    results.append([test_id, group, name, str(expected), str(actual), status])
    print(f"  [{status}] {test_id} {name}\n         expected: {expected}\n         actual  : {actual}")


def check(test_id, group, name, expected, actual):
    add(test_id, group, name, expected, actual, "PASS" if expected == actual else "FAIL")


def check_ok(test_id, group, name, expected_text, actual_text, ok):
    add(test_id, group, name, expected_text, actual_text, "PASS" if ok else "FAIL")


def skipped(test_id, group, name, why):
    add(test_id, group, name, "-", why, "SKIPPED")


def info(test_id, group, name, actual):
    add(test_id, group, name, "(for the report)", actual, "INFO")


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


spark = SparkSession.builder.appName("PaySimPhase3Tests").getOrCreate()
spark.sparkContext.setLogLevel("ERROR")

# ======================================================================================================
print("\n=== F) OPTIMIZATION CHANGES SPEED, NOT RESULTS ===")
base_gold, rr_gold, silver_path = f"{args.root}/gold", f"{args.rr_root}/gold", f"{args.root}/silver"
if os.path.exists(base_gold) and os.path.exists(rr_gold) and os.path.exists(silver_path):
    n_silver = spark.read.parquet(silver_path).count()
    stats = {}
    for label, path in (("baseline", base_gold), ("round_robin", rr_gold)):
        d = spark.read.parquet(path)
        row = d.agg(F.count("*").alias("n"),
                    F.sum(F.xxhash64(*d.columns).cast("decimal(38,0)")).alias("h")).collect()[0]
        per_split = {r["split"]: r["count"] for r in d.groupBy("split").count().collect()}
        stats[label] = {"n": row["n"], "h": str(row["h"]), "splits": dict(sorted(per_split.items()))}
    check("F1", "Optimization", "Baseline Gold and round-robin Gold both hold exactly the Silver rows",
          (n_silver, n_silver), (stats["baseline"]["n"], stats["round_robin"]["n"]))
    check("F2", "Optimization", "Same content: order-independent checksum of every Gold row is identical",
          stats["baseline"]["h"], stats["round_robin"]["h"])
    check("F3", "Optimization", "Same number of rows in train, validation and test",
          stats["baseline"]["splits"], stats["round_robin"]["splits"])
    folders = {name: sorted(x for x in os.listdir(p) if x.startswith("split="))
               for name, p in (("baseline", base_gold), ("round_robin", rr_gold))}
    check("F4", "Optimization", "Both layouts have the three split folders",
          ["split=test", "split=train", "split=validation"], folders["baseline"])
    check("F5", "Optimization", "Round-robin layout has the same three split folders",
          folders["baseline"], folders["round_robin"])
else:
    for tid, nm in (("F1", "row counts"), ("F2", "content checksum"), ("F3", "rows per split"), ("F4", "split folders"),
                    ("F5", "split folders (round-robin)")):
        skipped(tid, "Optimization", nm, "baseline or round-robin layers not found (run script 10 in both modes)")

# ======================================================================================================
print("\n=== G) BENCHMARK LOGS ARE TRUSTWORTHY ===")
logs = {"baseline": "results/baseline_benchmark.csv", "round_robin": "results/gold_experiment.csv",
        "scalability": "results/scalability_experiment.csv"}
loaded = {k: read_csv(p) for k, p in logs.items() if os.path.exists(p)}
if loaded:
    bad_rec = [(k, i + 1) for k, rows in loaded.items() for i, r in enumerate(rows) if r["reconciled"] != "True"]
    check("G1", "Benchmark logs", "Every logged run reconciled (Bronze = Silver + quarantined + duplicates)",
          [], bad_rec)
    bad_sum = [(k, i + 1) for k, rows in loaded.items() for i, r in enumerate(rows)
               if abs(float(r["t_e2e_s"]) - (float(r["t_bronze_s"]) + float(r["t_silver_s"]) + float(r["t_gold_s"]))) > 0.05]
    check("G2", "Benchmark logs", "Stage times add up: end to end = Bronze + Silver + Gold (within 0.05 s)", [], bad_sum)
    n_base = sum(1 for r in loaded.get("baseline", []) if r["cores"] == "4")
    n_rr = sum(1 for r in loaded.get("round_robin", []) if r["cores"] == "4")
    check_ok("G3", "Benchmark logs", "At least 3 runs on 4 cores for the baseline and for the round-robin Gold",
             ">= 3 and >= 3", f"{n_base} and {n_rr}", n_base >= 3 and n_rr >= 3)
    sc_rows = loaded.get("scalability", [])
    if sc_rows:
        off = [(r["gold_mode"], r["fraction"], r["rows_bronze"]) for r in sc_rows
               if abs(int(r["rows_bronze"]) / args.expected_rows - float(r["fraction"])) > 0.01]
        check("G4", "Benchmark logs", "Each scalability run sampled the intended share of the rows (within 1 point)", [], off)
    else:
        skipped("G4", "Benchmark logs", "Scalability sample sizes", "results/scalability_experiment.csv not found yet")
else:
    for tid in ("G1", "G2", "G3", "G4"):
        skipped(tid, "Benchmark logs", "benchmark log checks", "no benchmark CSV found in results/")

# ======================================================================================================
print("\n=== H) ML OUTPUT VALIDATION ===")
tc, ts, te, ss = ("results/threshold_check_spark.json", "results/model_selection.json",
                  "results/test_evaluation.json", "results/split_summary.csv")
if os.path.exists(tc):
    t = json.load(open(tc))
    check("H1", "ML output", "Spark-side search finds the frozen thresholds, confusion matrices and AUCs", True, t["all_match"])
else:
    skipped("H1", "ML output", "Spark-side threshold check", f"{tc} not found (run script 14)")
if os.path.exists(te) and os.path.exists(ts):
    sel, tev = json.load(open(ts))["models"], json.load(open(te))
    tm = tev.get("test") or tev.get("models") or tev.get("results") or tev       # script 06 stores the scores under "test"
    exp_thr = {k: sel[k]["threshold"] for k in sel}
    act_thr = {k: tm[k]["threshold_from_validation"] for k in exp_thr if k in tm}
    check("H2", "ML output", "Test scores used the thresholds frozen on validation (no tuning on test)", exp_thr, act_thr)
    if os.path.exists(ss):
        split_rows = {r["split"]: int(r["rows"]) for r in read_csv(ss)}
        sums = {k: tm[k]["tp"] + tm[k]["fp"] + tm[k]["fn"] + tm[k]["tn"] for k in exp_thr if k in tm}
        check("H3", "ML output", "Test confusion matrices add up to the number of test rows",
              {k: split_rows["test"] for k in sums}, sums)
    else:
        skipped("H3", "ML output", "Test confusion matrix totals", f"{ss} not found")
else:
    skipped("H2", "ML output", "Test used frozen thresholds", "test_evaluation.json or model_selection.json not found")
    skipped("H3", "ML output", "Test confusion matrix totals", "test_evaluation.json not found")
bt, fi = "results/ml_validation_by_type.csv", "results/rf_feature_importance.csv"
if os.path.exists(bt) and os.path.exists(ss):
    val_frauds = {r["split"]: int(r["frauds"]) for r in read_csv(ss)}["validation"]
    per_model = {}
    for r in read_csv(bt):
        per_model[r["model"]] = per_model.get(r["model"], 0) + int(r["frauds"])
    check("H4", "ML output", "Per-type validation results cover every validation fraud exactly once",
          {m: val_frauds for m in per_model}, per_model)
else:
    skipped("H4", "ML output", "Per-type results add up", f"{bt} not found (run script 14)")
if os.path.exists(fi):
    total = sum(float(r["importance"]) for r in read_csv(fi))
    check_ok("H5", "ML output", "Random Forest feature importances add up to 1", "1.0 (within 0.0001)", f"{total:.6f}",
             abs(total - 1.0) < 1e-4)
else:
    skipped("H5", "ML output", "Feature importances add up to 1", f"{fi} not found (run script 14)")

# ======================================================================================================
print("\n=== I) DISTRIBUTED EXECUTION (static check of the code) ===")
scripts = sorted(p for p in glob.glob(os.path.join(args.src, "*.py"))
                 if os.path.basename(p) != os.path.basename(__file__))      # this file contains the search words itself
bad = {}
collects = {}
for p in scripts:
    text = open(p, encoding="utf-8", errors="ignore").read()
    code = "\n".join(re.sub(r"#.*$", "", ln) for ln in text.splitlines())             # drop comments
    code = re.sub(r'""".*?"""', "", code, flags=re.S)                                   # drop docstrings
    hits = []
    if re.search(r"^\s*(import pandas|from pandas)", code, flags=re.M):
        hits.append("pandas import")
    if ".toPandas(" in code:
        hits.append("toPandas")
    if re.search(r"\b(pandas_udf|F\.udf|functions\.udf|@udf|\budf\()", code):
        hits.append("python udf")
    if hits:
        bad[os.path.basename(p)] = hits
    n = len(re.findall(r"\.collect\(\)", code))
    if n:
        collects[os.path.basename(p)] = n
check("I1", "Distributed execution", f"No pandas, no toPandas() and no Python UDF in the other {len(scripts)} scripts", {}, bad)
info("I2", "Distributed execution", "collect() calls per script (all return small results; the one larger case is "
     "script 04, 209,984 validation predictions, which script 14 repeats on Spark)", json.dumps(collects))

# ======================================================================================================
print("\n=== J) STORAGE AND PARTITIONING ===")
if os.path.exists(f"{args.root}/silver"):
    non_parquet = []
    for layer in ("bronze", "quarantine", "silver", "gold"):
        for folder, _, names in os.walk(f"{args.root}/{layer}"):
            non_parquet += [n for n in names if not (n.endswith(".parquet") or n.endswith(".crc") or n.startswith("_"))]
    check("J1", "Storage", "Every data file in the four layers is Parquet (no CSV or other format)", [], non_parquet)
    types = sorted(x.split("=", 1)[1] for x in os.listdir(f"{args.root}/silver") if x.startswith("type="))
    check_ok("J2", "Storage", "Silver is partitioned by type with valid type values only",
             "type folders, all valid, at least 2", types, set(types) <= VALID_TYPES and len(types) >= 2)
    rec_path = "results/baseline_benchmark_last.json"
    if os.path.exists(rec_path):
        rec = json.load(open(rec_path))["record"]
        mib = lambda b: round(b / 2 ** 20, 1)
        info("J3", "Storage", "Storage footprint of the last baseline run (MiB, Parquet snappy)",
             "CSV %s, Bronze %s, Silver %s, Gold %s" % (
                 mib(rec["csv_bytes"]), mib(rec["bronze_bytes"]), mib(rec["silver_bytes"]), mib(rec["gold_bytes"])))
    else:
        skipped("J3", "Storage", "Storage footprint", f"{rec_path} not found")
else:
    for tid in ("J1", "J2", "J3"):
        skipped(tid, "Storage", "storage checks", f"{args.root}/silver not found (run script 10)")

# ======================================================================================================
os.makedirs(args.out, exist_ok=True)
out_path = os.path.join(args.out, "phase3_tests.csv")
with open(out_path, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["id", "group", "test", "expected", "actual", "status"])
    w.writerows(results)
n_pass = sum(r[5] == "PASS" for r in results)
n_fail = sum(r[5] == "FAIL" for r in results)
n_skip = sum(r[5] == "SKIPPED" for r in results)
n_info = sum(r[5] == "INFO" for r in results)
print("\n=== SUMMARY ===")
for r in results:
    print(f"  {r[5]:<8} {r[0]:<4} {r[2][:110]}")
print(f"\n  {n_pass} passed, {n_fail} failed, {n_skip} skipped, {n_info} info   ->  saved {out_path}")

if args.hold > 0:
    import time
    print(f"Spark UI is open at http://localhost:4040 for {args.hold} seconds. Take your screenshots now.")
    time.sleep(args.hold)
spark.stop()
sys.exit(1 if n_fail else 0)
