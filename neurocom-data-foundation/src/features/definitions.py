from datetime import timedelta
from feast import Entity, Field, FeatureView, FileSource
from feast.types import Int64, Float32, String

# 1. Define the Entity (The "Key" for lookups)
user_entity = Entity(
    name="user_id", 
    join_keys=["user_id"],
    description="Unique identifier for a telecom subscriber"
)

# 2. Define the Source (Where Feast reads data from - Gold Layer)
# In production, this would be a DeltaSource or BigQuerySource
gold_source = FileSource(
    name="gold_daily_stats",
    path="s3a://neurocom-lake/gold/user_daily_features",  # Points to our Gold Delta Table
    timestamp_field="last_active_timestamp",
    file_format="parquet"
)

# 3. Define the Feature View (The actual features)
user_daily_stats_view = FeatureView(
    name="user_daily_stats",
    entities=[user_entity],
    ttl=timedelta(days=30),  # Features valid for 30 days
    schema=[
        Field(name="total_data_usage_24h", dtype=Int64),
        Field(name="avg_call_duration", dtype=Float32),
        Field(name="total_calls", dtype=Int64)
    ],
    online=True,
    source=gold_source,
    tags={"domain": "telecom", "team": "marketing"}
)

# List of definitions to export
definitions = [user_entity, user_daily_stats_view]