"""
04_train_fraud_models.py  -  Milestone 3: train and compare fraud classifiers with Spark MLlib.

Run from the project root (see README.md for the full docker command), e.g.:
    spark-submit --master "local[2]" --driver-memory 5g src/04_train_fraud_models.py

Reads : data/processed/train_parquet, data/processed/validation_parquet   (made by 03_prepare_features.py)
Writes: models/prep_pipeline, models/logistic_regression, models/random_forest
        results/model_selection.json

The TEST split is NOT touched here. It is used once, in the final evaluation script, after
the model and the decision threshold have been chosen on the validation split.
"""
import json
import math
import os
import time

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler
from pyspark.ml.classification import LogisticRegression, RandomForestClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.functions import vector_to_array

TRAIN_PATH = "data/processed/train_parquet"
VAL_PATH = "data/processed/validation_parquet"
MODEL_DIR = "models"
RESULTS_JSON = "results/model_selection.json"
SEED = 42

# Random Forest size. Each tree only looks at a random 10% of the training rows (subsamplingRate)
# so training stays fast on a laptop; with 50 trees the forest still sees plenty of data overall.
NUM_TREES = 50
MAX_DEPTH = 8
RF_SUBSAMPLING = 0.1

spark = SparkSession.builder.appName("PaySimTrain").getOrCreate()
spark.sparkContext.setLogLevel("ERROR")

# --- 1. Load the splits and add the final model columns -----------------------------------------------
# These are plain row-by-row transformations (nothing is learned from the data), so they are safe
# to apply to train and validation in exactly the same way.
#  * log1p: money amounts are extremely skewed (a few huge values). log1p(x) = log(1 + x) squeezes
#    them into a sensible range, which helps Logistic Regression a lot.
#  * hour_sin / hour_cos: hour 23 and hour 0 are neighbours on a clock. Two numbers on a circle
#    express that; the raw number 0..23 does not.
NUMERIC = ["log_amount", "log_old_balance_org", "log_old_balance_dest", "log_amount_to_old_balance",
           "hour_sin", "hour_cos", "drains_origin", "origin_zero_balance", "dest_zero_balance"]


def add_model_columns(d):
    return (d
            .withColumn("label", F.col("isFraud").cast("double"))
            .withColumn("log_amount", F.log1p("amount"))
            .withColumn("log_old_balance_org", F.log1p("oldbalanceOrg"))
            .withColumn("log_old_balance_dest", F.log1p("oldbalanceDest"))
            .withColumn("log_amount_to_old_balance", F.log1p("amount_to_old_balance"))
            .withColumn("hour_sin", F.sin(2 * math.pi * F.col("hour_of_day") / 24))
            .withColumn("hour_cos", F.cos(2 * math.pi * F.col("hour_of_day") / 24)))


train = add_model_columns(spark.read.parquet(TRAIN_PATH))
val = add_model_columns(spark.read.parquet(VAL_PATH))

# --- 2. Class weights --------------------------------------------------------------------------------------
# Fraud is ~0.09% of the training rows. Without help, a model can score well by almost always
# answering "normal". A class WEIGHT makes one fraud row count as much as many normal rows during
# training. Formula: weight = total / (2 * class_count), so both classes carry equal total weight.
print("\n=== 1) CLASS WEIGHTS (training split) ===")
n_total = train.count()
n_fraud = train.filter(F.col("label") == 1.0).count()
n_normal = n_total - n_fraud
w_fraud = n_total / (2.0 * n_fraud)
w_normal = n_total / (2.0 * n_normal)
print(f"rows={n_total:,}  fraud={n_fraud:,}  normal={n_normal:,}")
print(f"weight per fraud row = {w_fraud:,.2f}   weight per normal row = {w_normal:.4f}")
train = train.withColumn("weight", F.when(F.col("label") == 1.0, w_fraud).otherwise(w_normal))
val_fraud_rate = val.filter(F.col("label") == 1.0).count() / val.count()

# --- 3. Feature pipeline, FITTED ON TRAIN ONLY -----------------------------------------------------------------
#  StringIndexer     : turns 'PAYMENT', 'TRANSFER', ... into numbers (it LEARNS which categories exist)
#  OneHotEncoder     : turns each number into 0/1 columns, so no fake order is implied
#  VectorAssembler   : packs all features into the single 'features' vector MLlib models expect
# prep.fit(train) learns from the training rows only; the validation rows are only TRANSFORMED.
prep = Pipeline(stages=[
    StringIndexer(inputCol="type", outputCol="type_idx", handleInvalid="keep"),
    OneHotEncoder(inputCols=["type_idx"], outputCols=["type_vec"]),
    VectorAssembler(inputCols=["type_vec"] + NUMERIC, outputCol="features"),
])
prep_model = prep.fit(train)

# cache(): keep the prepared data in memory, because every training iteration re-reads it.
train_f = prep_model.transform(train).select("features", "label", "weight").cache()
val_f = prep_model.transform(val).select("features", "label").cache()
train_f.count()
val_f.count()

n_features = len(train_f.first()["features"])
labels = prep_model.stages[0].labelsArray[0]
type_names = [f"type={l}" for l in labels]
if n_features - len(NUMERIC) == len(labels) - 1:   # OneHotEncoder drops one category by default
    type_names = type_names[:-1]
feature_names = type_names + NUMERIC
if len(feature_names) != n_features:
    feature_names = [f"f{i}" for i in range(n_features)]

# --- 4. Train the two models -------------------------------------------------------------------------------------
print("\n=== 2) TRAINING ===")
t0 = time.time()
lr_model = LogisticRegression(
    featuresCol="features", labelCol="label", weightCol="weight",
    maxIter=100, regParam=1e-4, elasticNetParam=0.0,   # tiny L2 penalty keeps coefficients stable
    standardization=True,                              # scales features internally, using train data only
).fit(train_f)
t_lr = time.time() - t0
print(f"Logistic Regression trained in {t_lr:.0f} s")

t0 = time.time()
rf_model = RandomForestClassifier(
    featuresCol="features", labelCol="label", weightCol="weight",
    numTrees=NUM_TREES, maxDepth=MAX_DEPTH, subsamplingRate=RF_SUBSAMPLING, seed=SEED,
).fit(train_f)
t_rf = time.time() - t0
print(f"Random Forest trained in {t_rf:.0f} s")


# --- 5. Evaluate on the VALIDATION split --------------------------------------------------------------------------------
def best_f1_threshold(pairs):
    """pairs = [(probability_of_fraud, true_label), ...]. Try every distinct probability as a cut-off
    ('predict fraud if probability >= cut-off') and return the one with the best F1 score."""
    pairs = sorted(pairs, key=lambda t: -t[0])
    total_pos = sum(1 for _, y in pairs if y == 1.0)
    total = len(pairs)
    best = {"f1": -1.0}
    tp = fp = 0
    i = 0
    while i < total:
        thr = pairs[i][0]
        while i < total and pairs[i][0] == thr:     # handle ties: same probability -> same decision
            if pairs[i][1] == 1.0:
                tp += 1
            else:
                fp += 1
            i += 1
        precision = tp / (tp + fp)
        recall = tp / total_pos
        f1 = 2 * precision * recall / (precision + recall) if tp > 0 else 0.0
        if f1 > best["f1"]:
            best = {"threshold": thr, "precision": precision, "recall": recall, "f1": f1,
                    "tp": tp, "fp": fp, "fn": total_pos - tp, "tn": (total - total_pos) - fp}
    return best


def evaluate(model):
    pred = model.transform(val_f)
    pr_auc = BinaryClassificationEvaluator(labelCol="label", rawPredictionCol="rawPrediction",
                                           metricName="areaUnderPR").evaluate(pred)
    roc_auc = BinaryClassificationEvaluator(labelCol="label", rawPredictionCol="rawPrediction",
                                            metricName="areaUnderROC").evaluate(pred)
    rows = pred.select(vector_to_array("probability")[1].alias("p"), "label").collect()
    best = best_f1_threshold([(r["p"], r["label"]) for r in rows])
    best.update({"pr_auc": pr_auc, "roc_auc": roc_auc})
    return best


print("\n=== 3) VALIDATION RESULTS ===")
results = {"logistic_regression": evaluate(lr_model), "random_forest": evaluate(rf_model)}
results["logistic_regression"]["train_seconds"] = round(t_lr, 1)
results["random_forest"]["train_seconds"] = round(t_rf, 1)

print(f"Validation fraud rate = {100 * val_fraud_rate:.3f}%  "
      f"(a model guessing at random would get PR-AUC of about {val_fraud_rate:.4f})\n")
print(f"{'model':<22}{'PR-AUC':>8}{'ROC-AUC':>9}{'threshold':>11}{'precision':>11}{'recall':>8}{'F1':>8}")
for name, r in results.items():
    print(f"{name:<22}{r['pr_auc']:>8.4f}{r['roc_auc']:>9.4f}{r['threshold']:>11.4f}"
          f"{r['precision']:>11.4f}{r['recall']:>8.4f}{r['f1']:>8.4f}")

print("\nConfusion matrices on validation (at each model's own best-F1 threshold):")
for name, r in results.items():
    print(f"  {name}:  TP={r['tp']:,}  FP={r['fp']:,}  FN={r['fn']:,}  TN={r['tn']:,}")

selected = max(results, key=lambda k: results[k]["pr_auc"])
print(f"\nSelected model (highest validation PR-AUC): {selected}")

# --- 6. Which features matter? (useful for the report, and for explainability) -----------------------------------------
print("\n=== 4) WHAT EACH MODEL RELIES ON ===")
imp = sorted(zip(feature_names, rf_model.featureImportances.toArray()), key=lambda t: -t[1])
print("Random Forest feature importance (top 6):")
for n, v in imp[:6]:
    print(f"  {n:<28}{v:.3f}")
coef = sorted(zip(feature_names, lr_model.coefficients.toArray()), key=lambda t: -abs(t[1]))
print("Logistic Regression largest coefficients (positive = pushes towards 'fraud'):")
for n, v in coef[:6]:
    print(f"  {n:<28}{v:+.3f}")

# --- 7. Save everything the next scripts need ------------------------------------------------------------------------------
os.makedirs(os.path.dirname(RESULTS_JSON), exist_ok=True)
prep_model.write().overwrite().save(f"{MODEL_DIR}/prep_pipeline")
lr_model.write().overwrite().save(f"{MODEL_DIR}/logistic_regression")
rf_model.write().overwrite().save(f"{MODEL_DIR}/random_forest")
with open(RESULTS_JSON, "w") as f:
    json.dump({
        "selection_metric": "validation PR-AUC",
        "selected_model": selected,
        "validation_fraud_rate": val_fraud_rate,
        "class_weights": {"fraud": w_fraud, "normal": w_normal},
        "random_forest_settings": {"numTrees": NUM_TREES, "maxDepth": MAX_DEPTH,
                                   "subsamplingRate": RF_SUBSAMPLING},
        "models": results,
    }, f, indent=2)
print(f"\nSaved models to {MODEL_DIR}/ and results to {RESULTS_JSON}")
print("The test split has NOT been used yet.")

spark.stop()
