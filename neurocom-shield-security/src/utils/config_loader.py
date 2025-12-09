import os
from pydantic_settings import BaseSettings
from pydantic import Field
from functools import lru_cache

class SecurityConfig(BaseSettings):
    redis_url: str = Field("redis://localhost:6379", env="REDIS_URL")
    auth_secret: str = Field("super-secret-jwt-key", env="AUTH_SECRET")
    audit_log_path: str = "/var/log/neurocom/audit.jsonl"
    enable_shadow_mode: bool = False # If True, logs violations but doesn't block

    # Rate Limits
    rate_limit_per_min: int = 60
    
@lru_cache()
def load_config():
    return SecurityConfig()