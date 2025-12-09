from faster_whisper import WhisperModel
from src.utils.logger import get_logger
import os

logger = get_logger("WhisperSTT")

class VoiceTranscriber:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(VoiceTranscriber, cls).__new__(cls)
            cls._instance._load_model()
        return cls._instance

    def _load_model(self):
        # Using 'base' for demo speed, 'medium'/'large' for prod
        model_size = "base.en" 
        logger.info(f"Loading Whisper Model: {model_size}...")
        # compute_type="int8" speeds up inference on CPU/GPU
        self.model = WhisperModel(model_size, device="auto", compute_type="int8")

    def transcribe(self, audio_path: str) -> str:
        """
        Transcribes audio file to text.
        """
        try:
            segments, info = self.model.transcribe(audio_path, beam_size=5)
            text = " ".join([segment.text for segment in segments])
            logger.info(f"Transcribed ({info.language}): {text[:50]}...")
            return text.strip()
        except Exception as e:
            logger.error(f"STT Error: {e}")
            return ""