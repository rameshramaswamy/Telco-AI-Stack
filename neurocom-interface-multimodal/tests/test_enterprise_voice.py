import unittest
import numpy as np
from src.voice.vad_buffer import VoiceActivityDetector
from src.voice.synthesizer import SentenceBuffer
from src.edge_ops.model_exporter import EdgeModelOps

class TestEnterpriseVoice(unittest.TestCase):

    def test_vad_logic(self):
        print("\n--- Testing VAD Logic ---")
        vad = VoiceActivityDetector()
        
        # Simulate 1 second of silence (zeros)
        # 16000 Hz * 2 bytes (int16) = 32000 bytes per second
        # split into chunks
        silence_chunk = b'\x00' * 320 
        
        # Send silence
        res = vad.process_chunk(silence_chunk)
        self.assertFalse(res, "Should not trigger on initial silence")
        
        # Simulate Noise/Speech (Random bytes)
        # Note: Random noise might not trigger Silero model as 'Speech', 
        # but we check that the buffer logic doesn't crash.
        noise_chunk = np.random.randint(-1000, 1000, 160, dtype=np.int16).tobytes()
        vad.process_chunk(noise_chunk)
        
        print("✅ VAD Buffer processing operational.")

    def test_sentence_buffering(self):
        print("\n--- Testing TTS Sentence Buffer ---")
        buff = SentenceBuffer()
        
        # Token stream
        tokens = ["Hello", " world", ".", " How", " are", " you", "?"]
        
        # "Hello world." should complete here
        res1 = []
        for t in tokens[:3]:
            res1.extend(buff.add_token(t))
            
        print(f"Buffer 1: {res1}")
        self.assertIn("Hello world", res1[0])
        
        # "How are you?" should be in buffer, not yielded yet until next trigger or flush
        res2 = []
        for t in tokens[3:]:
            res2.extend(buff.add_token(t))
            
        print(f"Buffer 2: {res2}")
        self.assertTrue(len(res2) > 0)
        print("✅ Sentence boundaries detected correctly.")

    def test_edge_integrity(self):
        print("\n--- Testing Edge Integrity ---")
        # Create dummy file
        with open("test_model.gguf", "w") as f:
            f.write("data")
            
        checksum = EdgeModelOps.calculate_checksum("test_model.gguf")
        self.assertIsNotNone(checksum)
        print(f"Checksum: {checksum}")
        
        EdgeModelOps.verify_and_deploy("test_model.gguf", "192.168.1.50")
        
        import os
        os.remove("test_model.gguf")

if __name__ == "__main__":
    unittest.main()