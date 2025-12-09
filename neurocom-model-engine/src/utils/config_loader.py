import os
from pydantic_settings import BaseSettings
from pydantic import Field
from functools import lru_cache

class TrainingSettings(BaseSettings):
    output_dir: str = "models/checkpoints"
    logging_dir: str = "models/logs"
    mlflow_tracking_uri: str = Field("http://localhost:5000", env="MLFLOW_TRACKING_URI")
    experiment_name: str = "neurocom_slm_tuning"

class ModelSettings(BaseSettings):
    base_model: str = "microsoft/Phi-3-mini-4k-instruct"
    lora_rank: int = 64
    lora_alpha: int = 16
    batch_size: int = 4
    learning_rate: float = 2e-4
    epochs: int = 3

class PredictiveSettings(BaseSettings):
    churn_model_path: str = "models/registry/churn_v1.json"
    feature_store_path: str = "../neurocom-data-foundation/data" # Phase 1 link

class EngineSettings(BaseSettings):
    env: str = Field("dev", env="APP_ENV")
    train: TrainingSettings = TrainingSettings()
    model: ModelSettings = ModelSettings()
    pred: PredictiveSettings = PredictiveSettings()

@lru_cache()
def load_config():
    return EngineSettings()