import os
from pydantic_settings import BaseSettings
from pydantic import Field
from functools import lru_cache

class KafkaSettings(BaseSettings):
    bootstrap_servers: str = Field(..., env="KAFKA_BOOTSTRAP_SERVERS")
    group_id: str = Field("neurocom-group", env="KAFKA_GROUP_ID")
    auto_offset_reset: str = "latest"
    topics_cdrs: str = "telco-cdrs"
    topics_logs: str = "network-logs"
    schema_registry_url: str = Field(None, env="SCHEMA_REGISTRY_URL")

class StorageSettings(BaseSettings):
    endpoint_url: str = Field(..., env="S3_ENDPOINT")
    bucket_name: str = Field(..., env="S3_BUCKET")
    region: str = "us-east-1"
    # In Prod, these are None; handled by IAM Roles (IRSA)
    access_key: str = Field(None, env="AWS_ACCESS_KEY_ID")
    secret_key: str = Field(None, env="AWS_SECRET_ACCESS_KEY")

class AppSettings(BaseSettings):
    env: str = Field("dev", env="APP_ENV")
    kafka: KafkaSettings = KafkaSettings()
    storage: StorageSettings = StorageSettings()

@lru_cache()
def get_settings():
    return AppSettings()