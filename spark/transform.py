from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

DB_URL = "jdbc:postgresql://postgres:5432/stocks"
DB_PROPS = {
    "user": "airflow",
    "password": "airflow",
    "driver": "org.postgresql.Driver"
}

def create_spark_session():
    return SparkSession.builder \
        .appName("StockTransformation") \
        .config("spark.jars.packages", "org.postgresql:postgresql:42.6.0") \
        .config("spark.sql.legacy.timeParserPolicy", "LEGACY") \
        .master("local[*]") \
        .getOrCreate()

def read_raw_data(spark):
    logger.info("Reading raw stock data from PostgreSQL...")
    df = spark.read.jdbc(url=DB_URL, table="raw.stock_prices", properties=DB_PROPS)
    logger.info(f"Loaded {df.count()} rows")
    return df

def compute_features(df):
    logger.info("Computing technical indicators...")
    w   = Window.partitionBy("ticker").orderBy("date")
    w7  = Window.partitionBy("ticker").orderBy("date").rowsBetween(-6, 0)
    w30 = Window.partitionBy("ticker").orderBy("date").rowsBetween(-29, 0)

    df = df \
        .withColumn("sma_7",  F.avg("close").over(w7)) \
        .withColumn("sma_30", F.avg("close").over(w30)) \
        .withColumn("prev_close", F.lag("close", 1).over(w)) \
        .withColumn("daily_return",
            (F.col("close") - F.col("prev_close")) / F.col("prev_close") * 100) \
        .withColumn("volatility_7", F.stddev("daily_return").over(w7)) \
        .withColumn("avg_volume_7", F.avg("volume").over(w7)) \
        .withColumn("volume_spike",
            (F.col("volume") / F.col("avg_volume_7")).cast("double")) \
        .withColumn("target",
            F.when(F.lead("close", 1).over(w) > F.col("close"), 1).otherwise(0)) \
        .drop("prev_close", "avg_volume_7")

    df = df.filter(F.col("sma_30").isNotNull())
    df = df.filter(F.col("daily_return").isNotNull())
    logger.info(f"Feature computation done. {df.count()} rows after filtering.")
    return df

def write_processed(df, spark):
    logger.info("Writing to processed.stock_features...")

    from sqlalchemy import create_engine, text
    engine = create_engine("postgresql+psycopg2://airflow:airflow@postgres:5432/stocks")
    with engine.begin() as conn:
        conn.execute(text("CREATE SCHEMA IF NOT EXISTS processed;"))
        conn.execute(text("DROP TABLE IF EXISTS processed.stock_features;"))

    df.write.jdbc(
        url=DB_URL,
        table="processed.stock_features",
        mode="overwrite",
        properties=DB_PROPS
    )
    logger.info("Written to processed.stock_features successfully!")

def run():
    spark = create_spark_session()
    spark.sparkContext.setLogLevel("WARN")
    df = read_raw_data(spark)
    df = compute_features(df)
    write_processed(df, spark)
    spark.stop()
    logger.info("Spark session closed.")

if __name__ == "__main__":
    run()
