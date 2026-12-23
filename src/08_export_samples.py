"""
08_export_samples.py  -  Phase 2: export small CSV samples of the processed data for the submission.

Reads : data/processed/medallion/silver and gold   (made by 10_medallion_benchmark.py)
Writes: sample_output/silver_sample_1000.csv   1,000 rows of the cleaned data
        sample_output/gold_sample_1000.csv     the same kind of sample from Gold (with the window features and the split)

The full layers are hundreds of MB and are NOT submitted (data/ is in .gitignore). A sample is enough to show
what the processed data looks like.

IMPORTANT: the sample is made of 100 fraud rows and 900 normal rows on purpose, so that fraud is visible.
It is NOT representative of the real fraud rate (0.129 percent). The rows themselves are picked from the whole
layer (all steps, all types, all splits), not from the first files.

Run from the project root, e.g.:
    spark-submit --master "local[2]" --driver-memory 5g src/08_export_samples.py
"""
import argparse
import csv
import os
from collections import Counter

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

parser = argparse.ArgumentParser()
parser.add_argument("--root", default="data/processed/medallion")
parser.add_argument("--out", default="sample_output")
parser.add_argument("--fraud-rows", type=int, default=100)
parser.add_argument("--normal-rows", type=int, default=900)
args = parser.parse_args()

spark = SparkSession.builder.appName("PaySimExportSamples").getOrCreate()
spark.sparkContext.setLogLevel("ERROR")
os.makedirs(args.out, exist_ok=True)


def pick(df, n):
    """Choose n rows from ALL rows of df. Each row is ranked by a hash of its own values and the n lowest are kept.
    Every row has the same chance, and the choice does not depend on the order of the files or on the number of
    cores, so the same rows are chosen every time. (An earlier version used sample().limit(), which only took
    rows from the first files it read: Silver is stored by type and Gold by split, so the sample was biased.)"""
    return df.orderBy(F.xxhash64(*df.columns)).limit(n)


def take_sample(df, name):
    """Pick fraud and normal rows from the whole layer and save one CSV file."""
    fraud = pick(df.filter(F.col("isFraud") == 1), args.fraud_rows)
    normal = pick(df.filter(F.col("isFraud") == 0), args.normal_rows)
    sample = fraud.unionByName(normal).orderBy("step")
    rows = sample.collect()                      # at most 1,000 rows: safe to bring to the driver
    path = os.path.join(args.out, name)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(sample.columns)
        for r in rows:
            w.writerow(list(r))
    n_f = sum(1 for r in rows if r["isFraud"] == 1)
    print(f"  saved {path}: {len(rows):,} rows ({n_f} fraud, {len(rows) - n_f} normal), columns: {len(sample.columns)}")
    # Show how the sample is spread, so a biased sample is easy to notice.
    steps = [r["step"] for r in rows]
    print(f"    steps {min(steps)} to {max(steps)}")
    print("    all rows, by type  :", dict(sorted(Counter(r["type"] for r in rows).items())))
    print("    fraud rows, by type:", dict(sorted(Counter(r["type"] for r in rows if r["isFraud"] == 1).items())))
    if "split" in sample.columns:
        print("    rows by split      :", dict(sorted(Counter(r["split"] for r in rows).items())))


print("\n=== SAMPLES FOR THE SUBMISSION ===")
take_sample(spark.read.parquet(f"{args.root}/silver"), "silver_sample_1000.csv")
take_sample(spark.read.parquet(f"{args.root}/gold"), "gold_sample_1000.csv")
spark.stop()
