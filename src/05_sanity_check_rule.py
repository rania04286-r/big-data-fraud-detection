"""
05_sanity_check_rule.py  -  Is a Random Forest recall of 1.000 believable? Test with ONE simple rule.

Run from the project root (see README.md for the docker command), e.g.:
    spark-submit --master "local[2]" --driver-memory 5g 05_sanity_check_rule.py

Reads : data/processed/train_parquet, data/processed/validation_parquet   (made by 03_prepare_features.py)
Writes: results/sanity_check_rule.json

The rule has no learning and no parameters:
    predict FRAUD  when  type is TRANSFER or CASH_OUT  AND  amount == oldbalanceOrg
    (the transaction takes ALL the money out of the sender's account)

If this one-line rule already gets very high precision and recall, then a Random Forest reaching
recall 1.000 on the same data is not surprising: PaySim fraud is easy to spot with this pattern.
It says nothing about how hard real-world fraud is.
"""
import json
import os

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

TRAIN_PATH = "data/processed/train_parquet"
VAL_PATH = "data/processed/validation_parquet"
RESULTS_JSON = "results/sanity_check_rule.json"

spark = SparkSession.builder.appName("PaySimSanityRule").getOrCreate()
spark.sparkContext.setLogLevel("ERROR")


def evaluate(df, name):
    # the rule: money-moving type AND the whole balance is taken out (tiny tolerance for floats)
    rule = (F.col("type").isin("TRANSFER", "CASH_OUT")
            & (F.abs(F.col("amount") - F.col("oldbalanceOrg")) < 0.01)
            & (F.col("oldbalanceOrg") > 0))
    pred = df.withColumn("pred", rule.cast("int"))
    row = (pred.agg(
        F.sum(F.when((F.col("pred") == 1) & (F.col("isFraud") == 1), 1).otherwise(0)).alias("tp"),
        F.sum(F.when((F.col("pred") == 1) & (F.col("isFraud") == 0), 1).otherwise(0)).alias("fp"),
        F.sum(F.when((F.col("pred") == 0) & (F.col("isFraud") == 1), 1).otherwise(0)).alias("fn"),
        F.sum(F.when((F.col("pred") == 0) & (F.col("isFraud") == 0), 1).otherwise(0)).alias("tn"),
    ).collect()[0])
    tp, fp, fn, tn = int(row["tp"]), int(row["fp"]), int(row["fn"]), int(row["tn"])
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    print(f"{name:<11} rows={tp + fp + fn + tn:>9,}  TP={tp:>6,}  FP={fp:>7,}  FN={fn:>6,}  TN={tn:>9,}"
          f"   precision={precision:.4f}  recall={recall:.4f}  F1={f1:.4f}")
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4)}


print("\nRule: type in (TRANSFER, CASH_OUT) AND amount == oldbalanceOrg (sender account emptied)\n")
results = {"train": evaluate(spark.read.parquet(TRAIN_PATH), "train"),
           "validation": evaluate(spark.read.parquet(VAL_PATH), "validation")}

print("\nCompare with the models (validation): Logistic Regression precision 0.7626 / recall 0.7519,"
      "\n                                     Random Forest       precision 0.9992 / recall 1.0000")
print("If the rule is already close to the Random Forest numbers, the 1.000 comes from an easy pattern")
print("in the simulated data, not from a bug. The untouched TEST split is the real check.\n")

os.makedirs(os.path.dirname(RESULTS_JSON), exist_ok=True)
with open(RESULTS_JSON, "w") as f:
    json.dump(results, f, indent=2)
print(f"Saved {RESULTS_JSON}")
spark.stop()