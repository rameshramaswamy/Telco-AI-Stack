from pyspark.sql.functions import sum, count, avg, max
from src.utils.spark_session import get_spark_session

class GoldRefiner:
    def __init__(self, s3_bucket="neurocom-lake"):
        self.spark = get_spark_session("NeuroCom-Gold")
        self.silver_path = f"s3a://{s3_bucket}/silver/cdrs"
        self.gold_path = f"s3a://{s3_bucket}/gold/user_daily_features"

    def process_daily_features(self):
        """
        Aggregates Silver data into AI-ready features (Gold).
        """
        # Read Clean Silver Data
        df_silver = self.spark.read.format("delta").load(self.silver_path)

        # Feature Engineering Logic
        df_gold = df_silver.groupBy("user_id").agg(
            sum("data_usage_mb").alias("total_data_usage_24h"),
            avg("duration_sec").alias("avg_call_duration"),
            count("call_id").alias("total_calls"),
            max("timestamp").alias("last_active_timestamp")
        )

        # Write to Gold (Overwrite mode for daily batch)
        df_gold.write \
            .format("delta") \
            .mode("overwrite") \
            .save(self.gold_path)
        
        print(f"✅ Gold features written to {self.gold_path}")