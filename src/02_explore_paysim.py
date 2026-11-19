"""
02_explore_paysim.py  -  Milestone 1: read the REAL PaySim data with Spark and learn what is in it.

Run from the project root (see README.md for the full docker command), e.g.:
    spark-submit --master "local[2]" src/02_explore_paysim.py

Nothing here trains a model yet. The goal is to understand the data:
size, columns, missing values, how rare fraud is, and where fraud happens.
"""
import sys

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import (
    StructType, StructField, IntegerType, DoubleType, StringType
)

# --- Paths (relative to the project root, which Docker mounts as /workspace) ---------
# You can override the CSV path from the command line: spark-submit ... script.py other.csv
CSV_PATH = sys.argv[1] if len(sys.argv) > 1 else "data/raw/PS_20174392719_1491204439457_log.csv"
PARQUET_PATH = "data/processed/paysim_parquet"

# --- 1. Start Spark ------------------------------------------------------------------
# SparkSession is the entry point to everything: reading data, DataFrames, SQL.
spark = SparkSession.builder.appName("PaySimExplore").getOrCreate()
# Hide most INFO/WARN noise so our own prints are easy to read.
spark.sparkContext.setLogLevel("ERROR")

# --- 2. Describe the columns ourselves (explicit schema) -------------------------------
# If we let Spark guess types (inferSchema), it must read the whole 470 MB file an extra
# time just to guess. Giving the schema up front is faster and avoids wrong guesses.
schema = StructType([
    StructField("step", IntegerType(), True),             # 1 step = 1 simulated hour
    StructField("type", StringType(), True),              # PAYMENT, TRANSFER, CASH_OUT, ...
    StructField("amount", DoubleType(), True),
    StructField("nameOrig", StringType(), True),          # sender account
    StructField("oldbalanceOrg", DoubleType(), True),     # sender balance before
    StructField("newbalanceOrig", DoubleType(), True),    # sender balance after
    StructField("nameDest", StringType(), True),          # receiver account
    StructField("oldbalanceDest", DoubleType(), True),    # receiver balance before
    StructField("newbalanceDest", DoubleType(), True),    # receiver balance after
    StructField("isFraud", IntegerType(), True),          # TARGET label (1 = fraud)
    StructField("isFlaggedFraud", IntegerType(), True),   # an existing rule's flag
])

# --- 3. Read the CSV -------------------------------------------------------------------
# IMPORTANT: Spark is LAZY. This line only builds a plan; no data is read yet.
# The file is actually read when we call an "action" such as count() or show().
df = spark.read.option("header", True).schema(schema).csv(CSV_PATH)

# cache() asks Spark to keep the data in memory after the first action, so the many
# questions below do not each re-read and re-parse the CSV from disk.
df.cache()

# --- 4. Size of the data -----------------------------------------------------------------
print("\n=== 1) SIZE ===")
n_rows = df.count()  # first action: this is where the CSV is really read
print(f"Rows: {n_rows:,}   Columns: {len(df.columns)}")
print("Number of partitions (chunks Spark splits the data into):", df.rdd.getNumPartitions())

# --- 5. Schema and a peek at real rows -------------------------------------------------------
print("\n=== 2) SCHEMA AND FIRST ROWS ===")
df.printSchema()
df.show(5, truncate=False)

# --- 6. Missing values -------------------------------------------------------------------------
# For each column: count the rows where it is NULL. Expect all zeros for clean data.
print("\n=== 3) NULL COUNT PER COLUMN ===")
df.select([F.sum(F.col(c).isNull().cast("int")).alias(c) for c in df.columns]) \
  .show(truncate=False, vertical=True)

# --- 7. Class balance: how rare is fraud? ------------------------------------------------------
print("\n=== 4) CLASS BALANCE (isFraud) ===")
df.groupBy("isFraud").count().orderBy("isFraud").show()
n_fraud = df.filter(F.col("isFraud") == 1).count()
print(f"Fraud rows: {n_fraud:,}  ->  {100 * n_fraud / n_rows:.4f}% of all transactions")
print(f"A model that ALWAYS says 'not fraud' would still be {100 * (1 - n_fraud / n_rows):.2f}% accurate, "
      "so accuracy alone is NOT a useful metric here.")

# --- 8. Where does fraud happen? (DataFrame API) ------------------------------------------------
print("\n=== 5) BY TRANSACTION TYPE (DataFrame API) ===")
(df.groupBy("type")
   .agg(F.count("*").alias("transactions"),
        F.sum("isFraud").alias("frauds"),
        F.round(F.avg("amount"), 2).alias("avg_amount"))
   .orderBy(F.desc("transactions"))
   .show())

# --- 9. The same idea with Spark SQL --------------------------------------------------------------
# A "temp view" lets us query the DataFrame with ordinary SQL. Same engine underneath.
print("\n=== 6) FRAUD RATE BY TYPE (Spark SQL) ===")
df.createOrReplaceTempView("transactions")
spark.sql("""
    SELECT type,
           COUNT(*)                                        AS transactions,
           SUM(isFraud)                                    AS frauds,
           ROUND(100.0 * SUM(isFraud) / COUNT(*), 4)       AS fraud_pct
    FROM transactions
    GROUP BY type
    ORDER BY fraud_pct DESC
""").show()

# --- 10. Do fraudulent amounts look different? -------------------------------------------------------
print("\n=== 7) AMOUNT: FRAUD vs NORMAL ===")
(df.groupBy("isFraud")
   .agg(F.round(F.avg("amount"), 2).alias("avg_amount"),
        F.round(F.percentile_approx("amount", 0.5), 2).alias("median_amount"),
        F.round(F.max("amount"), 2).alias("max_amount"))
   .orderBy("isFraud")
   .show())

# --- 11. Time range (we will use 'step' for a chronological train/test split later) -------------------
print("\n=== 8) TIME RANGE (step = simulated hour) ===")
df.agg(F.min("step").alias("first_step"), F.max("step").alias("last_step")).show()

# --- 12. Save as Parquet ---------------------------------------------------------------------------------
# Parquet is a compressed, column-based format built for Spark: much smaller and faster to
# read than CSV, and it remembers the schema. Later scripts will read this instead of the CSV.
print("\n=== 9) SAVING PARQUET ===")
df.write.mode("overwrite").parquet(PARQUET_PATH)
print("Saved to:", PARQUET_PATH, "(a FOLDER of part files - that is normal for Spark)")

spark.stop()
