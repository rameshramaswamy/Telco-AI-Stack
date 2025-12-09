from pyspark.sql import SparkSession
from src.config_loader import get_settings

def get_spark_session(app_name="NeuroCom-Enterprise"):
    settings = get_settings()
    
    builder = SparkSession.builder.appName(app_name) \
        .config("spark.jars.packages", "io.delta:delta-core_2.12:2.4.0,org.apache.hadoop:hadoop-aws:3.3.4") \
        .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension") \
        .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog") \
        .config("spark.hadoop.fs.s3a.impl", "org.apache.hadoop.fs.s3a.S3AFileSystem") \
        .config("spark.hadoop.fs.s3a.committer.name", "directory") \
        .config("spark.sql.sources.commitProtocolClass", "org.apache.spark.sql.execution.datasources.SQLHadoopMapReduceCommitProtocol") \
        .config("spark.hadoop.fs.s3a.endpoint", settings.storage.endpoint_url) \
        .config("spark.hadoop.fs.s3a.path.style.access", "true") \
        .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer") \
        .config("spark.kryoserializer.buffer.max", "512m") \
        .config("spark.sql.adaptive.enabled", "true") \
        .config("spark.sql.adaptive.coalescePartitions.enabled", "true") \
        .config("spark.sql.adaptive.skewJoin.enabled", "true") \
        .config("spark.sql.shuffle.partitions", "200") \
        .config("spark.sql.parquet.compression.codec", "zstd") \
        .config("spark.sql.delta.compression.codec", "zstd") \
        .config("spark.dynamicAllocation.enabled", "true") \
        .config("spark.dynamicAllocation.shuffleTracking.enabled", "true") \
        .config("spark.dynamicAllocation.minExecutors", "1") \
        .config("spark.dynamicAllocation.maxExecutors", "10") \
        .config("spark.dynamicAllocation.executorIdleTimeout", "60s")

    # Auth logic
    if settings.storage.access_key:
        builder = builder.config("spark.hadoop.fs.s3a.access.key", settings.storage.access_key) \
                         .config("spark.hadoop.fs.s3a.secret.key", settings.storage.secret_key)

    return builder.getOrCreate()