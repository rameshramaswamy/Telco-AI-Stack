from transformers import AutoProcessor, BarkModel
import torch
import numpy as np
from src.utils.logger import get_logger
import re

logger = get_logger("BarkTTS")


class SentenceBuffer:
    """
    Accumulates tokens and yields full sentences for smoother TTS.
    """
    def __init__(self):
        self.buffer = ""
        self.sentence_endings = re.compile(r'(?<=[.?!])\s')

    def add_token(self, token: str):
        self.buffer += token
        # Split logic
        sentences = self.sentence_endings.split(self.buffer)
        
        if len(sentences) > 1:
            # We have at least one complete sentence
            to_yield = sentences[:-1]
            self.buffer = sentences[-1] # Keep incomplete part
            return to_yield
        return []
    
class VoiceSynthesizer:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(VoiceSynthesizer, cls).__new__(cls)
            cls._instance._load_model()
        return cls._instance

    def _load_model(self):
        logger.info("Loading Bark TTS Model (This may take time)...")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.processor = AutoProcessor.from_pretrained("suno/bark-small")
        self.model = BarkModel.from_pretrained("suno/bark-small").to(self.device)
        # Optimization: Flash Attention if available (Prod only)
        # self.model.enable_cpu_offload() 

    def generate_stream(self, text: str):
        """
        Generates audio and yields chunks (Simulated streaming for Bark).
        Bark is naturally autoregressive but slow to stream token-by-token in Python.
        In Enterprise Prod, we'd use a C++ Server or Streaming FastPitch.
        """
        inputs = self.processor(text, voice_preset="v2/en_speaker_6", return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            # Generate full audio array
            audio_array = self.model.generate(**inputs)
            audio_array = audio_array.cpu().numpy().squeeze()

        # Chunk logic to simulate streaming over WebSocket
        chunk_size = 24000 # 1 second chunks at 24kHz
        for i in range(0, len(audio_array), chunk_size):
            yield audio_array[i:i+chunk_size]

    def stream_response(self, text_iterator):
        """
        Consumes an LLM text stream, buffers sentences, and yields audio.
        """
        sentence_buffer = SentenceBuffer()
        
        for token in text_iterator:
            sentences = sentence_buffer.add_token(token)
            for sentence in sentences:
                if sentence.strip():
                    logger.info(f"Synthesizing: {sentence}")
                    # Reuse existing generate logic
                    for chunk in self.generate_stream(sentence):
                        yield chunk
        
        # Flush remaining
        if sentence_buffer.buffer.strip():
            for chunk in self.generate_stream(sentence_buffer.buffer):
                yield chunk