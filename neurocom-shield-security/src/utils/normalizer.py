import base64
import binascii
import unicodedata
import re
from src.utils.logger import get_logger

logger = get_logger("InputNormalizer")

class InputSanitizer:
    def __init__(self):
        # Regex to detect potential Base64 strings (length > 20, valid chars)
        self.b64_pattern = re.compile(r'^[A-Za-z0-9+/]{20,}={0,2}$')

    def normalize(self, text: str) -> str:
        """
        Canonicalizes input text to defeat evasion techniques.
        """
        if not text: return ""

        # 1. Unicode Normalization (NFKC)
        # Converts homoglyphs (e.g., ℍ to H, ﬁ to fi)
        text = unicodedata.normalize('NFKC', text)

        # 2. Base64 Detection & Decoding
        # Attackers often hide prompts in Base64
        # We look for long strings that look like B64 and try to decode them
        words = text.split()
        decoded_chunks = []
        for word in words:
            if self.b64_pattern.match(word):
                try:
                    # Try decode
                    decoded = base64.b64decode(word).decode('utf-8')
                    # If valid utf-8 text, replace the blob with the text
                    decoded_chunks.append(decoded)
                    logger.warning(f"🚨 Detected and Decoded Base64 payload: {decoded[:20]}...")
                except (binascii.Error, UnicodeDecodeError):
                    decoded_chunks.append(word)
            else:
                decoded_chunks.append(word)
        
        text = " ".join(decoded_chunks)

        # 3. Leetspeak / Invisible Character Stripping
        # Remove zero-width spaces often used to break tokenizers
        text = text.replace('\u200b', '').replace('\u200c', '')
        
        return text.strip()