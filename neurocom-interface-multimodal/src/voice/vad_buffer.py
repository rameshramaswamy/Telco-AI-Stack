import numpy as np
import torch
from src.utils.logger import get_logger

logger = get_logger("VADBuffer")

class VoiceActivityDetector:
    def __init__(self, threshold=0.5, sample_rate=16000):
        self.model, utils = torch.hub.load(
            repo_or_dir='snakers4/silero-vad',
            model='silero_vad',
            force_reload=False,
            onnx=False
        )
        self.get_speech_timestamps, _, _, _, _ = utils
        self.threshold = threshold
        self.sample_rate = sample_rate
        self.buffer = []
        self.silence_frames = 0
        
        # Calibration: 700ms of silence @ 20ms chunks approx 35 frames
        self.silence_limit = 35 

    def process_chunk(self, audio_chunk: bytes) -> bool:
        """
        Returns True if silence is detected after speech (End of Turn).
        """
        # Convert bytes to float32 tensor
        audio_int16 = np.frombuffer(audio_chunk, dtype=np.int16)
        audio_float32 = audio_int16.astype(np.float32) / 32768.0
        
        # VAD Inference
        speech_prob = self.model(torch.from_numpy(audio_float32), self.sample_rate).item()
        
        if speech_prob > self.threshold:
            self.silence_frames = 0
            self.buffer.append(audio_chunk) # Accumulate speech
            return False
        else:
            self.silence_frames += 1
            # Only count silence if we have some speech in buffer
            if len(self.buffer) > 0 and self.silence_frames > self.silence_limit:
                return True # End of Turn detected
            
            if len(self.buffer) > 0:
                 self.buffer.append(audio_chunk) # Keep silence for natural trail-off
            
            return False

    def get_audio(self) -> bytes:
        """Returns the accumulated audio and clears buffer."""
        data = b''.join(self.buffer)
        self.buffer = []
        self.silence_frames = 0
        return data