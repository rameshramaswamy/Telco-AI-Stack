import unittest
import os
from src.voice.transcriber import VoiceTranscriber
from src.edge_ops.quantizer import ModelQuantizer

class TestInterface(unittest.TestCase):

    def test_transcription_loading(self):
        print("\n--- Testing Whisper Loading ---")
        # Just test model load, not actual inference (requires audio file)
        stt = VoiceTranscriber()
        self.assertIsNotNone(stt.model)
        print("✅ Whisper loaded successfully.")

    def test_edge_export(self):
        print("\n--- Testing Edge Quantization Export ---")
        # Create dummy model dir
        os.makedirs("models/raw_model", exist_ok=True)
        os.makedirs("models/edge_out", exist_ok=True)
        
        exporter = ModelQuantizer("models/raw_model", "models/edge_out")
        path = exporter.export_to_gguf()
        
        self.assertTrue(os.path.exists(path))
        print(f"✅ Artifact created at {path}")

if __name__ == "__main__":
    unittest.main()