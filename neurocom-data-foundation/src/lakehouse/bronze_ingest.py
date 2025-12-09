import signal
import sys
from pyspark.sql.functions import col, from_json, current_timestamp, year, month, dayofmonth
from pyspark.sql.types import StructType, StringType, IntegerType, LongType
from src.utils.spark_session import get_spark_session
from src.config_loader import get_settings
from src.utils.logger import get_logger

logger = get_logger("BronzeIngest")

class BronzePipeline:
    def __init__(self):
        self.settings = get_settings()
        self.spark = get_spark_session("NeuroCom-Bronze")
        self.s3_base = f"s3a://{self.settings.storage.bucket_name}"
        self.running = True
        
        # Graceful Shutdown Signal Handler
        signal.signal(signal.SIGINT, self.shutdown)
        signal.signal(signal.SIGTERM, self.shutdown)

    def shutdown(self, signum, frame):
        logger.warning("Shutdown signal received. Stopping stream safely...")
        self.running = False

    def get_cdr_schema(self):
        return StructType() \
            .add("call_id", StringType()) \
            .add("user_id", StringType()) \
            .add("duration_sec", IntegerType()) \
            .add("data_usage_mb", LongType()) \
            .add("timestamp", StringType()) \
            .add("tower_id", StringType())

    def run(self):
        # OPTIMIZATION: Enable Auto-Compaction to prevent "Small File Problem"
        self.spark.conf.set("spark.databricks.delta.optimizeWrite.enabled", "true")
        self.spark.conf.set("spark.databricks.delta.autoCompact.enabled", "true")

        logger.info("Starting Bronze Ingestion Stream (Optimized)...")
        
        df_stream = self.spark.readStream \
            .format("kafka") \
            .option("kafka.bootstrap.servers", self.settings.kafka.bootstrap_servers) \
            .option("subscribe", self.settings.kafka.topics_cdrs) \
            .option("startingOffsets", "latest") \
            .option("maxOffsetsPerTrigger", 100000) \
            .option("failOnDataLoss", "false") \
            .load()

        schema = self.get_cdr_schema()
        
        df_parsed = df_stream.select(
            from_json(col("value").cast("string"), schema).alias("data"),
            col("timestamp").alias("kafka_ingest_time")
        ).select("data.*", "kafka_ingest_time") \
         .withColumn("bronze_ingest_time", current_timestamp()) \
         .withColumn("year", year(col("kafka_ingest_time"))) \
         .withColumn("month", month(col("kafka_ingest_time"))) \
         .withColumn("day", dayofmonth(col("kafka_ingest_time")))

        # OPTIMIZATION: Partitioning by Date for faster downstream queries
        query = df_parsed.writeStream \
            .format("delta") \
            .outputMode("append") \
            .partitionBy("year", "month", "day") \
            .option("checkpointLocation", f"{self.s3_base}/bronze/checkpoints/cdrs") \
            .option("path", f"{self.s3_base}/bronze/cdrs") \
            .option("mergeSchema", "true") \
            .trigger(processingTime='60 seconds') \
            .start()

        logger.info(f"Stream running. Writing to {self.s3_base}/bronze/cdrs")
        
        # Loop to keep main thread alive and allow signal handling
        while self.running and query.isActive:
            query.awaitTermination(timeout=1)
            
        if not self.running:
            query.stop()
            logger.info("Stream stopped gracefully.")

if __name__ == "__main__":
    BronzePipeline().run()