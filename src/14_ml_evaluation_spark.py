"""
14_ml_evaluation_spark.py  -  Phase 3: finish the ML evaluation on Spark, with no large collect() and no re-tuning.

Why this script exists
    In Phase 2 we named one weak point openly: script 04 pulled the 209,984 validation predictions to the driver
    with collect() to search the best decision threshold in plain Python. This script repeats that search INSIDE
    Spark (aggregations and a window function, only one result row travels to the driver) and checks that it
    finds exactly the threshold we froze in Phase 2. It also adds the analysis a final evaluation needs.

What it does (all on the VALIDATION split; the test split is NOT touched, it was scored once in script 06)
    1. Loads the saved models (no training) and re-scores validation.
    2. Threshold check: best-F1 threshold found by Spark versus the frozen one in results/model_selection.json
       (same threshold, same confusion matrix, same PR-AUC and ROC-AUC).
    3. Feature importance of the Random Forest and the coefficients of Logistic Regression (from the saved models).
    4. Results by transaction type at the frozen threshold, plus money-based numbers: how much fraud money is
       caught and how much money sits in false alarms.

Run from the project root (see README.md). It needs NumPy, so use the project image fraud-spark:4.1.3:
    spark-submit --master "local[2]" --driver-memory 5g src/14_ml_evaluation_spark.py

Reads : data/processed/validation_parquet, models/*, results/model_selection.json
Writes: results/threshold_check_spark.json, results/rf_feature_importance.csv, results/lr_coefficients.csv,
        results/ml_validation_by_type.csv

Note on the window in step 2: the window has no partitionBy (we need one global running total over the sorted
probabilities), so Spark moves the aggregated table (one row per distinct probability) into ONE partition. That
table has at most as many rows as there are validation rows, and it is processed by an executor, not collected
by the driver. For a table of billions of rows one would bucket the probabilities first (approximate threshold).
"""
import csv
import json
import math
import os
import sys
import time

from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F
from pyspark.ml import PipelineModel
from pyspark.ml.classification import LogisticRegressionModel, RandomForestClassificationModel
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.functions import vector_to_array

VAL_PATH = "data/processed/validation_parquet"
MODEL_DIR = "models"
SELECTION_JSON = "results/model_selection.json"
OUT = "results"
# Same list, same order as in 04_train_fraud_models.py (the feature names depend on it).
NUMERIC = ["log_amount", "log_old_balance_org", "log_old_balance_dest", "log_amount_to_old_balance",
           "hour_sin", "hour_cos", "drains_origin", "origin_zero_balance", "dest_zero_balance"]

spark = SparkSession.builder.appName("PaySimMlEvaluationSpark").getOrCreate()
sc = spark.sparkContext
sc.setLogLevel("ERROR")

with open(SELECTION_JSON) as f:
    selection = json.load(f)
frozen = selection["models"]

prep_model = PipelineModel.load(f"{MODEL_DIR}/prep_pipeline")
models = {"logistic_regression": LogisticRegressionModel.load(f"{MODEL_DIR}/logistic_regression"),
          "random_forest": RandomForestClassificationModel.load(f"{MODEL_DIR}/random_forest")}


def add_model_columns(d):               # copied from 04 and 06: plain row-by-row formulas, nothing is learned
    return (d.withColumn("label", F.col("isFraud").cast("double"))
             .withColumn("log_amount", F.log1p("amount"))
             .withColumn("log_old_balance_org", F.log1p("oldbalanceOrg"))
             .withColumn("log_old_balance_dest", F.log1p("oldbalanceDest"))
             .withColumn("log_amount_to_old_balance", F.log1p("amount_to_old_balance"))
             .withColumn("hour_sin", F.sin(2 * math.pi * F.col("hour_of_day") / 24))
             .withColumn("hour_cos", F.cos(2 * math.pi * F.col("hour_of_day") / 24)))


val = prep_model.transform(add_model_columns(spark.read.parquet(VAL_PATH))).select(
    "features", "label", "type", "amount").cache()
n_val = val.count()
n_fraud = val.filter(F.col("label") == 1.0).count()
print(f"\nValidation split: {n_val:,} rows, {n_fraud:,} frauds ({100 * n_fraud / n_val:.3f}%). Test split not used.")


def spark_best_threshold(scored):
    """scored has columns p (probability of fraud) and label. Returns the best-F1 row, computed on Spark.
    Same rule as script 04: try every distinct probability as cut-off ('fraud if p >= cut-off'), keep the best F1,
    and on a tie the highest cut-off."""
    per_p = scored.groupBy("p").agg(F.sum("label").alias("pos"), (F.count("*") - F.sum("label")).alias("neg"))
    w = Window.orderBy(F.desc("p")).rowsBetween(Window.unboundedPreceding, Window.currentRow)
    cum = per_p.withColumn("tp", F.sum("pos").over(w)).withColumn("fp", F.sum("neg").over(w))
    total_pos = scored.agg(F.sum("label")).collect()[0][0]
    total = scored.count()
    cum = (cum.withColumn("precision", F.col("tp") / (F.col("tp") + F.col("fp")))
              .withColumn("recall", F.col("tp") / F.lit(total_pos))
              .withColumn("f1", F.when(F.col("tp") > 0, 2 * F.col("precision") * F.col("recall")
                                       / (F.col("precision") + F.col("recall"))).otherwise(0.0)))
    best = cum.orderBy(F.desc("f1"), F.desc("p")).limit(1).collect()[0]        # ONE row to the driver
    tp, fp = int(best["tp"]), int(best["fp"])
    return {"threshold": best["p"], "precision": best["precision"], "recall": best["recall"], "f1": best["f1"],
            "tp": tp, "fp": fp, "fn": int(total_pos) - tp, "tn": (total - int(total_pos)) - fp}


# ---------------------------------------------------------------------------------------------------------
print("\n=== 1) THRESHOLD CHECK ON SPARK (replaces the Phase 2 collect of all validation predictions) ===")
check, preds = {}, {}
for name, model in models.items():
    pred = model.transform(val)
    preds[name] = pred
    scored = pred.select(vector_to_array("probability")[1].alias("p"), "label")
    t0 = time.time()
    best = spark_best_threshold(scored)
    secs = time.time() - t0
    pr = BinaryClassificationEvaluator(labelCol="label", rawPredictionCol="rawPrediction",
                                       metricName="areaUnderPR").evaluate(pred)
    roc = BinaryClassificationEvaluator(labelCol="label", rawPredictionCol="rawPrediction",
                                        metricName="areaUnderROC").evaluate(pred)
    fz = frozen[name]
    same_thr = abs(best["threshold"] - fz["threshold"]) <= 1e-12
    same_cm = (best["tp"], best["fp"], best["fn"], best["tn"]) == (fz["tp"], fz["fp"], fz["fn"], fz["tn"])
    same_f1 = abs(best["f1"] - fz["f1"]) <= 1e-9
    same_auc = abs(pr - fz["pr_auc"]) <= 1e-9 and abs(roc - fz["roc_auc"]) <= 1e-9
    check[name] = {"frozen_threshold": fz["threshold"], "spark_threshold": best["threshold"],
                   "same_threshold": same_thr, "same_confusion_matrix": same_cm, "same_f1": same_f1,
                   "same_pr_auc_and_roc_auc": same_auc, "spark_f1": best["f1"], "frozen_f1": fz["f1"],
                   "tp": best["tp"], "fp": best["fp"], "fn": best["fn"], "tn": best["tn"],
                   "pr_auc": pr, "roc_auc": roc, "seconds_on_spark": round(secs, 1),
                   "rows_collected_to_driver": 1}
    print(f"  {name:<20} frozen {fz['threshold']:.6f} | Spark {best['threshold']:.6f} | "
          f"threshold {'SAME' if same_thr else 'DIFFERENT'} | confusion matrix {'SAME' if same_cm else 'DIFFERENT'} | "
          f"F1 {'SAME' if same_f1 else 'DIFFERENT'} | PR-AUC and ROC-AUC {'SAME' if same_auc else 'DIFFERENT'} "
          f"({secs:.1f} s, 1 row collected)")
all_ok = all(v["same_threshold"] and v["same_confusion_matrix"] and v["same_f1"] and v["same_pr_auc_and_roc_auc"]
             for v in check.values())
print("  Spark finds the frozen thresholds:", "YES" if all_ok else "NO (investigate before reporting)")
os.makedirs(OUT, exist_ok=True)
with open(os.path.join(OUT, "threshold_check_spark.json"), "w") as f:
    json.dump({"validation_rows": n_val, "all_match": all_ok, "models": check}, f, indent=2)

# ---------------------------------------------------------------------------------------------------------
print("\n=== 2) WHAT THE MODELS RELY ON (from the saved models, nothing retrained) ===")
labels = prep_model.stages[0].labelsArray[0]
rf = models["random_forest"]
lr = models["logistic_regression"]
n_features = len(rf.featureImportances)
type_names = [f"type={x}" for x in labels]
if n_features - len(NUMERIC) == len(labels) - 1:       # OneHotEncoder drops one category by default
    type_names = type_names[:-1]
names = type_names + NUMERIC
if len(names) != n_features:
    names = [f"f{i}" for i in range(n_features)]
imp = sorted(zip(names, rf.featureImportances.toArray()), key=lambda t: -t[1])
coef = sorted(zip(names, lr.coefficients.toArray()), key=lambda t: -abs(t[1]))
with open(os.path.join(OUT, "rf_feature_importance.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["feature", "importance"])
    w.writerows([(n, round(v, 6)) for n, v in imp])
with open(os.path.join(OUT, "lr_coefficients.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["feature", "coefficient"])
    w.writerows([(n, round(v, 6)) for n, v in coef])
print("  Random Forest importance (top 6):  " + " | ".join(f"{n} {v:.3f}" for n, v in imp[:6]))
print("  Logistic Regression coefficients:  " + " | ".join(f"{n} {v:+.2f}" for n, v in coef[:6]))

# ---------------------------------------------------------------------------------------------------------
print("\n=== 3) VALIDATION RESULTS BY TRANSACTION TYPE AND IN MONEY (frozen thresholds) ===")
rows_out = []
for name, pred in preds.items():
    thr = frozen[name]["threshold"]
    flagged = vector_to_array("probability")[1] >= F.lit(thr)
    pos, neg = F.col("label") == 1.0, F.col("label") == 0.0
    agg = (pred.groupBy("type").agg(
        F.count("*").alias("rows"),
        F.sum(F.when(pos, 1).otherwise(0)).alias("frauds"),
        F.sum(F.when(flagged & pos, 1).otherwise(0)).alias("tp"),
        F.sum(F.when(flagged & neg, 1).otherwise(0)).alias("fp"),
        F.sum(F.when(~flagged & pos, 1).otherwise(0)).alias("fn"),
        F.sum(F.when(pos, F.col("amount")).otherwise(0.0)).alias("fraud_amount"),
        F.sum(F.when(flagged & pos, F.col("amount")).otherwise(0.0)).alias("fraud_amount_caught"),
        F.sum(F.when(flagged & neg, F.col("amount")).otherwise(0.0)).alias("false_alarm_amount"))
        .orderBy("type").collect())                     # at most 5 rows (one per transaction type)
    tot = {k: 0 for k in ("rows", "frauds", "tp", "fp", "fn", "fraud_amount", "fraud_amount_caught", "false_alarm_amount")}
    for r in agg:
        d = r.asDict()
        for k in tot:
            tot[k] += d[k]
        p_ = d["tp"] / (d["tp"] + d["fp"]) if d["tp"] + d["fp"] else None
        r_ = d["tp"] / (d["tp"] + d["fn"]) if d["tp"] + d["fn"] else None
        rows_out.append({"model": name, "type": d["type"], "rows": d["rows"], "frauds": d["frauds"], "tp": d["tp"],
                         "fp": d["fp"], "fn": d["fn"],
                         "precision": None if p_ is None else round(p_, 4), "recall": None if r_ is None else round(r_, 4),
                         "fraud_amount": round(d["fraud_amount"], 2), "fraud_amount_caught": round(d["fraud_amount_caught"], 2),
                         "false_alarm_amount": round(d["false_alarm_amount"], 2)})
    caught_pct = 100 * tot["fraud_amount_caught"] / tot["fraud_amount"] if tot["fraud_amount"] else float("nan")
    print(f"  {name:<20} frauds {tot['frauds']:,} | caught {tot['tp']:,} | missed {tot['fn']:,} | false alarms {tot['fp']:,} | "
          f"fraud money caught {caught_pct:.1f}% | money in false alarms {tot['false_alarm_amount']:,.0f}")
    for r in (x for x in rows_out if x["model"] == name and x["frauds"] > 0):
        print(f"      {r['type']:<10} frauds {r['frauds']:>6,} precision {r['precision']} recall {r['recall']} "
              f"(missed {r['fn']:,}, false alarms {r['fp']:,})")
with open(os.path.join(OUT, "ml_validation_by_type.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
    w.writeheader()
    w.writerows(rows_out)
print(f"\nSaved: {OUT}/threshold_check_spark.json, rf_feature_importance.csv, lr_coefficients.csv, ml_validation_by_type.csv")
print("The largest collect() in this script returns 1 row (the threshold) or at most 5 rows (types).")
val.unpersist()
spark.stop()
