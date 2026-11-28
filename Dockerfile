# Spark image + NumPy.
# The official Spark image has Python but not NumPy, and Spark MLlib (pyspark.ml) needs NumPy.
# Build once with:   docker build -t fraud-spark:4.1.3 .
FROM spark:4.1.3-scala2.13-java17-python3-r-ubuntu

USER root
RUN apt-get update \
 && apt-get install -y --no-install-recommends python3-numpy \
 && rm -rf /var/lib/apt/lists/*
USER spark
