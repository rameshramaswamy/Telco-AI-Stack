from delta.tables import DeltaTable
from pyspark.sql.functions import col, to_date, current_timestamp
from src.utils.spark_session import get_spark_session
from src.config_loader import get_settings
from src.utils.logger import get_logger
from src.utils.quality_gate import DataQualityGuard 


logger = get_logger("SilverCleanse")

class SilverPipeline:
    def __init__(self):
        self.settings = get_settings()
        self.spark = get_spark_session("NeuroCom-Silver")
        self.bronze_path = f"s3a://{self.settings.storage.bucket_name}/bronze/cdrs"
        self.silver_path = f"s3a://{self.settings.storage.bucket_name}/silver/cdrs"

    def maintain_table(self):
        """
        OPTIMIZATION: Optimize Z-Order and Vacuum old versions to save storage cost and improve speed.
        """
        logger.info("Maintenance: Optimizing & Vacuuming Silver Table...")
        delta_table = DeltaTable.forPath(self.spark, self.silver_path)
        
        # 1. Compact small files
        delta_table.optimize().executeCompaction()
        
        # 2. Z-Order: Colocates related data physically. 
        # Crucial for Telco: Users often query by 'user_id' OR 'tower_id'
        delta_table.optimize().executeZOrderBy("user_id", "tower_id")
        
        # 3. Vacuum: Remove files older than 7 days (Save storage)
        # Note: Set 'spark.databricks.delta.retentionDurationCheck.enabled' to false if < 168 hours needed
        delta_table.vacuum(retentionHours=168) 

    def run_batch(self):
        logger.info("Reading Bronze data for cleansing...")
        
        # OPTIMIZATION: Read only new data using Change Data Feed or simply incremental logic if needed
        # For this phase, we stick to batch state logic
        df_bronze = self.spark.read.format("delta").load(self.bronze_path)

        # --- OPTIMIZATION: QUALITY GATE ---
        # We run checks on the raw bronze data before heavy transformation
        dq = DataQualityGuard(df_bronze)
        if not dq.validate_silver_requirements():
            logger.critical("Batch failed Quality Gates. Aborting Silver write to prevent contamination.")
            # In production, this would trigger a PagerDuty alert
            return 
        
        df_clean = df_bronze \
            .filter(col("user_id").isNotNull()) \
            .filter((col("duration_sec") >= 0) & (col("data_usage_mb") >= 0)) \
            .withColumn("processing_date", to_date(col("timestamp"))) \
            .dropDuplicates(["call_id"])

        if not DeltaTable.isDeltaTable(self.spark, self.silver_path):
            df_clean.write.format("delta").partitionBy("processing_date").save(self.silver_path)
        else:
            dt = DeltaTable.forPath(self.spark, self.silver_path)
            dt.alias("tgt").merge(
                df_clean.alias("src"), "tgt.call_id = src.call_id"
            ).whenMatchedUpdateAll().whenNotMatchedInsertAll().execute()

        self.maintain_table()
        logger.info("Silver Batch & Maintenance Complete.")

if __name__ == "__main__":
    SilverPipeline().run_batch()