"""
07_sql_analyses.py  -  Phase 2: five Spark SQL analyses (S1 to S5) on the Silver layer.

Reads : data/processed/medallion/silver   (made by 10_medallion_benchmark.py)
        data/processed/medallion/gold     (only used by S4, to cross-check the window feature)
Writes: results/sql_s1_fraud_by_type.csv, sql_s2_fraud_by_day.csv, sql_s3_sender_drained.csv,
        sql_s4_busiest_receivers.csv, sql_s4_check.csv, sql_s5_followed_by_cash_out.csv,
        sql_join_comparison.csv, sql_s5_join_plans.txt

Run from the project root (see README.md for the full docker command), e.g.:
    spark-submit --master "local[2]" --driver-memory 5g src/07_sql_analyses.py
Optional: keep the Spark UI alive for N seconds at the end, so you can take screenshots
(add  -p 4040:4040  to the docker run command, then open http://localhost:4040):
    spark-submit --master "local[2]" --driver-memory 5g src/07_sql_analyses.py --hold 300

What each analysis answers
    S1  How many transactions and frauds per transaction type?
    S2  How does the fraud rate change from day to day?
    S3  Is fraud more common when the transaction takes all of the sender's money?
    S4  The 24-step window feature written in plain SQL (and checked against the Gold layer).
    S5  A real JOIN: do receivers of TRANSFERs later CASH OUT? Run twice (shuffle join, then
        broadcast join) to see how the physical plan changes.
"""
import argparse
import csv
import io
import os
import time
from contextlib import redirect_stdout

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

# --- Command line options (all optional) ------------------------------------------------------
parser = argparse.ArgumentParser()
parser.add_argument("--root", default="data/processed/medallion", help="folder with bronze/silver/gold")
parser.add_argument("--out", default="results", help="folder for the small result tables")
parser.add_argument("--hold", type=int, default=0, help="seconds to keep the Spark UI open at the end")
args = parser.parse_args()

SILVER, GOLD = f"{args.root}/silver", f"{args.root}/gold"
os.makedirs(args.out, exist_ok=True)

# --- 1. Start Spark and load the data ----------------------------------------------------------
spark = SparkSession.builder.appName("PaySimSqlAnalyses").getOrCreate()
sc = spark.sparkContext
sc.setLogLevel("ERROR")
print(f"\nSpark {spark.version} | master: {sc.master} | cores: {sc.defaultParallelism} | "
      f"shuffle partitions: {spark.conf.get('spark.sql.shuffle.partitions')}")

# Reading is lazy: this only looks at the Parquet footers. The folder is partitioned by 'type', so
# Spark rebuilds the 'type' column from the folder names (type=PAYMENT, type=TRANSFER, ...).
silver = spark.read.parquet(SILVER)
silver.createOrReplaceTempView("silver")      # now we can write SQL against the name "silver"

print("\n=== 0) WHAT WE LOADED ===")
silver.printSchema()
n_silver = silver.count()                     # first action: Spark really reads the data here
print(f"Rows in Silver: {n_silver:,} | input partitions: {silver.rdd.getNumPartitions()}")


def save_csv(df, name):
    """Show a small result table and save it as one CSV file in results/.
    Every table saved here has at most a few dozen rows, so collect() is safe."""
    rows = df.collect()
    df.show(50, truncate=False)
    path = os.path.join(args.out, name)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(df.columns)
        for r in rows:
            w.writerow(list(r))
    print(f"  saved {path}")
    return rows


# --- S1. Fraud by transaction type ---------------------------------------------------------------
print("\n=== S1) FRAUD BY TRANSACTION TYPE ===")
S1 = """
    SELECT type,
           COUNT(*)                                              AS transactions,
           SUM(isFraud)                                          AS frauds,
           ROUND(100.0 * SUM(isFraud) / COUNT(*), 4)             AS fraud_pct,
           ROUND(AVG(amount), 2)                                 AS avg_amount,
           ROUND(SUM(CASE WHEN isFraud = 1 THEN amount ELSE 0 END), 2) AS fraud_amount
    FROM silver
    GROUP BY type
    ORDER BY frauds DESC, type
"""
save_csv(spark.sql(S1), "sql_s1_fraud_by_type.csv")

# --- S2. Fraud by day ------------------------------------------------------------------------------
print("\n=== S2) FRAUD BY DAY (day = 24 simulated hours) ===")
S2 = """
    SELECT day,
           COUNT(*)                                  AS transactions,
           SUM(isFraud)                              AS frauds,
           ROUND(100.0 * SUM(isFraud) / COUNT(*), 4) AS fraud_pct
    FROM silver
    GROUP BY day
    ORDER BY day
"""
save_csv(spark.sql(S2), "sql_s2_fraud_by_day.csv")

# --- S3. Does the transaction take all of the sender's money? -------------------------------------
# Same definition as the feature 'drains_origin' in 03_prepare_features.py: amount >= oldbalanceOrg.
# It only uses numbers that are known before the transaction is finished.
print("\n=== S3) FRAUD RATE WHEN THE SENDER IS DRAINED OR NOT ===")
S3 = """
    WITH flagged AS (
        SELECT type, isFraud,
               CASE WHEN amount >= oldbalanceOrg THEN 'drains_sender' ELSE 'keeps_balance' END AS sender_after
        FROM silver
    )
    SELECT type, sender_after,
           COUNT(*)                                  AS transactions,
           SUM(isFraud)                              AS frauds,
           ROUND(100.0 * SUM(isFraud) / COUNT(*), 4) AS fraud_pct
    FROM flagged
    GROUP BY type, sender_after
    ORDER BY type, sender_after
"""
save_csv(spark.sql(S3), "sql_s3_sender_drained.csv")

# --- S4. The 24-step window feature, written in SQL --------------------------------------------------
# For every transaction: how many transactions did the RECEIVING account get in the previous 24
# steps, and how much money? "24 PRECEDING AND 1 PRECEDING" means the 24 steps before this one and
# never this step or the future, so there is no leakage. It is the same rule as the DataFrame code in
# 10_medallion_benchmark.py (Window.partitionBy("nameDest").orderBy("step").rangeBetween(-24, -1)).
print("\n=== S4) 24-STEP WINDOW PER RECEIVING ACCOUNT (Spark SQL) ===")
S4_WINDOW = """
    SELECT nameDest, step,
           COUNT(*) OVER w                    AS dest_txn_count_24h,
           COALESCE(SUM(amount) OVER w, 0.0)  AS dest_amount_sum_24h
    FROM silver
    WINDOW w AS (PARTITION BY nameDest ORDER BY step RANGE BETWEEN 24 PRECEDING AND 1 PRECEDING)
"""
# The window needs all rows of one account together, so Spark shuffles (moves) the data by nameDest.
# We summarise per account right away, so the big per-row table never has to be kept or printed.
per_receiver = spark.sql(f"""
    SELECT nameDest,
           COUNT(*)                         AS rows_n,
           SUM(dest_txn_count_24h)          AS count_sum,
           SUM(dest_amount_sum_24h)         AS amount_sum,
           MAX(dest_txn_count_24h)          AS max_24h_count,
           ROUND(MAX(dest_amount_sum_24h), 2) AS max_24h_amount
    FROM ({S4_WINDOW}) t
    GROUP BY nameDest
""")
per_receiver.cache()        # we use this table twice below (top 10 and the check), so keep it in memory
per_receiver.createOrReplaceTempView("per_receiver")

save_csv(spark.sql("""
    SELECT nameDest, max_24h_count, max_24h_amount
    FROM per_receiver
    ORDER BY max_24h_count DESC, nameDest
    LIMIT 10
"""), "sql_s4_busiest_receivers.csv")

# Cross-check: the SQL version must give the same totals as the Gold layer made with the DataFrame API.
sql_tot = per_receiver.agg(F.sum("rows_n").alias("n"), F.sum("count_sum").alias("c"),
                           F.sum("amount_sum").alias("a")).first()
gold_tot = (spark.read.parquet(GOLD)
            .agg(F.count("*").alias("n"), F.sum("dest_txn_count_24h").alias("c"),
                 F.sum("dest_amount_sum_24h").alias("a")).first())
rel_diff = abs(sql_tot["a"] - gold_tot["a"]) / max(abs(gold_tot["a"]), 1.0)
same = (sql_tot["n"] == gold_tot["n"]) and (sql_tot["c"] == gold_tot["c"]) and rel_diff < 1e-9
print(f"  SQL version : rows={sql_tot['n']:,}  sum of counts={sql_tot['c']:,}  sum of amounts={sql_tot['a']:,.2f}")
print(f"  Gold layer  : rows={gold_tot['n']:,}  sum of counts={gold_tot['c']:,}  sum of amounts={gold_tot['a']:,.2f}")
print("  SQL window equals the Gold DataFrame window:", "YES" if same else "NO (investigate)")
check_path = os.path.join(args.out, "sql_s4_check.csv")
with open(check_path, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["version", "rows", "sum_of_counts", "sum_of_amounts", "same_as_gold"])
    w.writerow(["sql_window", sql_tot["n"], sql_tot["c"], round(sql_tot["a"], 2), same])
    w.writerow(["gold_dataframe_window", gold_tot["n"], gold_tot["c"], round(gold_tot["a"], 2), same])
print(f"  saved {check_path}")
per_receiver.unpersist()

# --- S5. A real JOIN: do receivers of TRANSFERs later cash out? ----------------------------------------
# Idea: a typical fraud pattern is "money is transferred to an account, then that account cashes it out".
# To keep the join from multiplying rows, we first reduce CASH_OUT to ONE row per account:
# the last step in which that account made a cash-out.
print("\n=== S5) JOIN: TRANSFER RECEIVERS THAT LATER CASH OUT ===")
spark.sql("SELECT nameDest, step, isFraud FROM silver WHERE type = 'TRANSFER'").createOrReplaceTempView("transfers_v")
spark.sql("""SELECT nameOrig AS account, MAX(step) AS last_cashout_step
             FROM silver WHERE type = 'CASH_OUT' GROUP BY nameOrig""").createOrReplaceTempView("cashout_v")
S5 = """
    SELECT t.isFraud,
           COUNT(*)                                                       AS transfers,
           SUM(CASE WHEN c.account IS NOT NULL THEN 1 ELSE 0 END)         AS followed_by_cash_out,
           ROUND(100.0 * SUM(CASE WHEN c.account IS NOT NULL THEN 1 ELSE 0 END) / COUNT(*), 2) AS followed_pct
    FROM transfers_v t
    LEFT JOIN cashout_v c
           ON t.nameDest = c.account AND c.last_cashout_step >= t.step
    GROUP BY t.isFraud
    ORDER BY t.isFraud
"""
s5_rows = save_csv(spark.sql(S5), "sql_s5_followed_by_cash_out.csv")

# Second part of S5: join only the FRAUD transfers to the cash-out table.
# Fraud transfers are a tiny table, so a broadcast join (copy the small table to every core, no shuffle
# of the big table) is justified. We run the same query twice and compare the physical plans.
spark.sql("SELECT nameDest, step FROM transfers_v WHERE isFraud = 1").createOrReplaceTempView("fraud_transfers_v")
n_small = spark.table("fraud_transfers_v").count()
print(f"\n  Small side (fraud transfers): {n_small:,} rows. Big side (accounts with a cash-out): "
      f"{spark.table('cashout_v').count():,} rows.")


def join_variant(label, hint):
    """Run the fraud-transfer join once, return (strategy found in the plan, seconds, matched rows, plan text)."""
    q = f"""
        SELECT {hint} COUNT(*) AS matched
        FROM cashout_v c
        JOIN fraud_transfers_v f
          ON f.nameDest = c.account AND c.last_cashout_step >= f.step
    """
    t0 = time.time()
    df = spark.sql(q)
    matched = df.collect()[0]["matched"]
    secs = round(time.time() - t0, 2)
    buf = io.StringIO()
    with redirect_stdout(buf):
        df.explain()                      # after the action, this prints the plan Spark really used
    plan = buf.getvalue()
    strategy = ("BroadcastHashJoin" if "BroadcastHashJoin" in plan
                else "SortMergeJoin" if "SortMergeJoin" in plan else "other")
    print(f"  {label:<28} strategy={strategy:<18} matched={matched:,}  time={secs} s (one run)")
    return strategy, secs, matched, plan


old_threshold = spark.conf.get("spark.sql.autoBroadcastJoinThreshold")
spark.conf.set("spark.sql.autoBroadcastJoinThreshold", "-1")      # -1 = never broadcast on its own
# A Spark SQL hint is written right after the word SELECT. For the plain variant the hint is empty,
# so both queries have exactly the same shape.
shuffle_res = join_variant("shuffle join (forced)", "")
spark.conf.set("spark.sql.autoBroadcastJoinThreshold", old_threshold)
broadcast_res = join_variant("broadcast join (hint)", "/*+ BROADCAST(f) */")
# (The shuffle variant ran first, so the broadcast variant may profit from files already in the OS cache.
#  These are single runs, only to show how the plan changes. The real comparison, with 3 runs and the
#  median, is the Phase 3 experiment.)

# The two joins must agree with each other and with the S5 table above.
print("  Both variants give the same number of matches:", "YES" if shuffle_res[2] == broadcast_res[2] else "NO")
s5_fraud_followed = [r["followed_by_cash_out"] for r in s5_rows if r["isFraud"] == 1]
print("  Same number as the S5 table above (fraud transfers followed by a cash-out):",
      "YES" if s5_fraud_followed and s5_fraud_followed[0] == shuffle_res[2] else "NO")
with open(os.path.join(args.out, "sql_join_comparison.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["variant", "join_strategy", "seconds_one_run", "matched_rows", "small_side_rows"])
    w.writerow(["shuffle_forced", shuffle_res[0], shuffle_res[1], shuffle_res[2], n_small])
    w.writerow(["broadcast_hint", broadcast_res[0], broadcast_res[1], broadcast_res[2], n_small])
with open(os.path.join(args.out, "sql_s5_join_plans.txt"), "w") as f:
    f.write("=== shuffle join (autoBroadcastJoinThreshold = -1) ===\n" + shuffle_res[3])
    f.write("\n=== broadcast join (BROADCAST hint) ===\n" + broadcast_res[3])
print(f"  saved {os.path.join(args.out, 'sql_join_comparison.csv')} and sql_s5_join_plans.txt")
# On screen we only show the lines that name the join (the full plans are in sql_s5_join_plans.txt).
for label, res in (("shuffle join", shuffle_res), ("broadcast join", broadcast_res)):
    final_plan = res[3].split("== Initial Plan ==")[0]
    print(f"\n--- {label}: join lines of the final physical plan ---")
    for line in final_plan.splitlines():
        if "Join" in line or "BroadcastExchange" in line:
            print("  " + line.strip()[:150])

# --- 6. Optional: keep the Spark UI alive for screenshots -----------------------------------------------
if args.hold > 0:
    print(f"Spark UI is open at http://localhost:4040 for {args.hold} seconds. Take your screenshots now.")
    time.sleep(args.hold)
spark.stop()
