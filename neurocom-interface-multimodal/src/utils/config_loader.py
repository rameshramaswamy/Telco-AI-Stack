import os
import yaml
from pydantic_settings import BaseSettings
from functools import lru_cache

class VoiceSettings(BaseSettings):
    vad_threshold: float = 0.5
    silence_duration_ms: int = 700  # Wait 700ms silence before triggering STT
    sample_rate: int = 16000
    stt_model: str = "systran/faster-whisper-small" # Faster for real-time

class EdgeSettings(BaseSettings):
    quantization_type: str = "q4_k_m"
    model_output_dir: str = "models/edge_optimized"

class InterfaceConfig(BaseSettings):
    voice: VoiceSettings = VoiceSettings()
    edge: EdgeSettings = EdgeSettings()

@lru_cache()
def load_config():
    return InterfaceConfig()