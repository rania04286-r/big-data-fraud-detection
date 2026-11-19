
from pyspark.sql import SparkSession

# this is to start Spark
spark = (
    SparkSession.builder
    .appName("FraudDetectionProject")
    .getOrCreate()
)
spark.sparkContext.setLogLevel("ERROR")
# Small example dataset
transactions = [
    (1, "PAYMENT", 200.0, 0),
    (2, "TRANSFER", 15000.0, 1),
    (3, "CASH_OUT", 500.0, 0),
    (4, "TRANSFER", 25000.0, 1),
    (5, "PAYMENT", 120.0, 0),
]

columns = ["id", "type", "amount", "is_fraud"]

df = spark.createDataFrame(transactions, columns)

print("ALL TRANSACTIONS")
df.show()

print("FRAUD VS NORMAL TRANSACTIONS")
df.groupBy("is_fraud").count().show()

print("TOTAL TRANSACTIONS:", df.count())

spark.stop()
