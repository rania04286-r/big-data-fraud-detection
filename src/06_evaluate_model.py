"""
06_evaluate_model.py  -  Final evaluation on the TEST split. Nothing is tuned here.

Run from the project root (see README.md for the full docker command), e.g.:
    spark-submit --master "local[2]" --driver-memory 5g src/06_evaluate_model.py

Reads : results/model_selection.json           (made by 04: which model won, and its threshold)
        models/prep_pipeline, models/random_forest, models/logistic_regression   (made by 04)
        data/processed/test_parquet            (made by 03; never used before this script)
Writes: results/test_evaluation.json

THE RULES OF THIS SCRIPT
  * The model and the decision threshold were chosen on the VALIDATION split in script 04.
    This script only READS them. It never searches for a better threshold on the test data.
  * The test split is meant to be scored ONCE. If you run the script again, it stops and
    reminds you, unless you add the word --again (for example to take a screenshot).
  * Whatever the test numbers turn out to be, we report them honestly, including a drop
    from validation. A drop is a real finding, not a failure.
"""
import json
import math
import os
import sys
import time

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml import PipelineModel
from pyspark.ml.classification import LogisticRegressionModel, RandomForestClassificationModel
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.functions import vector_to_array

TEST_PATH = "data/processed/test_parquet"
MODEL_DIR = "models"
SELECTION_JSON = "results/model_selection.json"
RESULTS_JSON = "results/test_evaluation.json"

# --- 0. Guard: the test split should be scored once ----------------------------------------------------------------
if os.path.exists(RESULTS_JSON) and "--again" not in sys.argv:
    print(f"\n{RESULTS_JSON} already exists, so the test split has already been scored.")
    print("Looking at the test data again and again turns it into a second validation set.")
    print("If you really need to re-run (for example for a screenshot), add --again at the end.\n")
    sys.exit(0)

spark = SparkSession.builder.appName("PaySimFinalEvaluation").getOrCreate()
spark.sparkContext.setLogLevel("ERROR")

# --- 1. Read the frozen choices from script 04 -------------------------------------------------------------------------
with open(SELECTION_JSON) as f:
    selection = json.load(f)
selected = selection["selected_model"]
val_results = selection["models"]
print("\n=== 1) FROZEN CHOICES (made on the validation split) ===")
print(f"Selected model : {selected}   (highest validation PR-AUC)")
for name, r in val_results.items():
    print(f"  {name:<22} threshold={r['threshold']:.4f}   validation PR-AUC={r['pr_auc']:.4f}")

# --- 2. Load the saved preparation pipeline and the saved models --------------------------------------------------
prep_model = PipelineModel.load(f"{MODEL_DIR}/prep_pipeline")
models = {
    "logistic_regression": LogisticRegressionModel.load(f"{MODEL_DIR}/logistic_regression"),
    "random_forest": RandomForestClassificationModel.load(f"{MODEL_DIR}/random_forest"),
}


# --- 3. Test data with EXACTLY the same extra columns as script 04 ---------------------------------------------
# (These are plain row-by-row formulas. Nothing is learned from the test rows.)
def add_model_columns(d):
    return (d
            .withColumn("label", F.col("isFraud").cast("double"))
            .withColumn("log_amount", F.log1p("amount"))
            .withColumn("log_old_balance_org", F.log1p("oldbalanceOrg"))
            .withColumn("log_old_balance_dest", F.log1p("oldbalanceDest"))
            .withColumn("log_amount_to_old_balance", F.log1p("amount_to_old_balance"))
            .withColumn("hour_sin", F.sin(2 * math.pi * F.col("hour_of_day") / 24))
            .withColumn("hour_cos", F.cos(2 * math.pi * F.col("hour_of_day") / 24)))


test = add_model_columns(spark.read.parquet(TEST_PATH))
# prep_model was FITTED on train in script 04. Here it is only applied (transform), never fitted.
test_f = prep_model.transform(test).select("features", "label").cache()
n_test = test_f.count()
n_fraud = test_f.filter(F.col("label") == 1.0).count()
test_fraud_rate = n_fraud / n_test
print("\n=== 2) TEST SPLIT ===")
print(f"rows={n_test:,}  fraud={n_fraud:,}  fraud rate={100 * test_fraud_rate:.3f}%")
print(f"(validation fraud rate was {100 * selection['validation_fraud_rate']:.3f}%, "
      f"so precision and PR-AUC are not directly comparable between the two splits)")


# --- 4. Score each model at its OWN frozen validation threshold ------------------------------------------------
def score(name, model):
    threshold = val_results[name]["threshold"]            # frozen, never changed here
    pred = model.transform(test_f)
    pr_auc = BinaryClassificationEvaluator(labelCol="label", rawPredictionCol="rawPrediction",
                                           metricName="areaUnderPR").evaluate(pred)
    roc_auc = BinaryClassificationEvaluator(labelCol="label", rawPredictionCol="rawPrediction",
                                            metricName="areaUnderROC").evaluate(pred)
    p = vector_to_array("probability")[1]
    flagged = p >= F.lit(threshold)
    row = pred.agg(
        F.sum(F.when(flagged & (F.col("label") == 1.0), 1).otherwise(0)).alias("tp"),
        F.sum(F.when(flagged & (F.col("label") == 0.0), 1).otherwise(0)).alias("fp"),
        F.sum(F.when(~flagged & (F.col("label") == 1.0), 1).otherwise(0)).alias("fn"),
        F.sum(F.when(~flagged & (F.col("label") == 0.0), 1).otherwise(0)).alias("tn"),
    ).collect()[0]
    tp, fp, fn, tn = (int(row[k]) for k in ("tp", "fp", "fn", "tn"))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"threshold_from_validation": threshold, "pr_auc": pr_auc, "roc_auc": roc_auc,
            "precision": precision, "recall": recall, "f1": f1,
            "false_alarm_rate": fp / (fp + tn) if fp + tn else 0.0,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}


print("\n=== 3) TEST RESULTS (one evaluation, thresholds frozen on validation) ===")
t0 = time.time()
test_results = {name: score(name, m) for name, m in models.items()}
print(f"Scored both models in {time.time() - t0:.0f} s\n")

print(f"{'model':<22}{'PR-AUC':>8}{'ROC-AUC':>9}{'threshold':>11}{'precision':>11}{'recall':>8}{'F1':>8}")
for name, r in test_results.items():
    star = "  <- selected" if name == selected else "  (reference only)"
    print(f"{name:<22}{r['pr_auc']:>8.4f}{r['roc_auc']:>9.4f}{r['threshold_from_validation']:>11.4f}"
          f"{r['precision']:>11.4f}{r['recall']:>8.4f}{r['f1']:>8.4f}{star}")

print("\nConfusion matrices on the test split:")
for name, r in test_results.items():
    print(f"  {name}:  TP={r['tp']:,}  FP={r['fp']:,}  FN={r['fn']:,}  TN={r['tn']:,}")

# --- 5. Validation versus test for the selected model ---------------------------------------------------------------
v, t = val_results[selected], test_results[selected]
print(f"\n=== 4) {selected.upper()}: VALIDATION VERSUS TEST ===")
print(f"{'metric':<12}{'validation':>12}{'test':>10}{'change':>10}")
for key, label in [("pr_auc", "PR-AUC"), ("roc_auc", "ROC-AUC"), ("precision", "precision"),
                   ("recall", "recall"), ("f1", "F1")]:
    print(f"{label:<12}{v[key]:>12.4f}{t[key]:>10.4f}{t[key] - v[key]:>+10.4f}")
print("\nHow to read this: a small change means the validation result carried over to later,")
print("unseen days. A big drop means the model relied on patterns that were specific to the")
print("earlier period. Either way, this is the number we report. This is still simulated data,")
print("so a good result here does not show that real fraud is this easy.")

# --- 6. Save -------------------------------------------------------------------------------------------------------------------
os.makedirs(os.path.dirname(RESULTS_JSON), exist_ok=True)
with open(RESULTS_JSON, "w") as f:
    json.dump({
        "note": "Scored once on the untouched test split. Model and thresholds were chosen on validation.",
        "selected_model": selected,
        "test_rows": n_test, "test_fraud": n_fraud, "test_fraud_rate": test_fraud_rate,
        "validation_fraud_rate": selection["validation_fraud_rate"],
        "test": test_results,
        "validation": {k: v_ for k, v_ in val_results.items()},
    }, f, indent=2)
print(f"\nSaved {RESULTS_JSON}")
spark.stop()
