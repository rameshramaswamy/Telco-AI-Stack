from pydantic_settings import BaseSettings
from pydantic import Field
from functools import lru_cache

class DatabaseSettings(BaseSettings):
    url: str = Field("postgresql://postgres:password@localhost:5432/neurocom_brain", env="DATABASE_URL")
    pool_min: int = 5
    pool_max: int = 20

class LLMSettings(BaseSettings):
    base_url: str = Field("http://localhost:8000/v1", env="VLLM_URL")
    api_key: str = Field("neurocom-key", env="VLLM_API_KEY")
    model_name: str = "meta-llama/Meta-Llama-3-70B-Instruct"

class OrchestratorSettings(BaseSettings):
    env: str = Field("production", env="APP_ENV")
    db: DatabaseSettings = DatabaseSettings()
    llm: LLMSettings = LLMSettings()
    enable_tracing: bool = True # LangSmith / OpenTelemetry

@lru_cache()
def load_config():
    return OrchestratorSettings()