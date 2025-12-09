import re
from src.utils.logger import get_logger

logger = get_logger("InjectionDefense")

class JailbreakDetector:
    """
    Detects attempts to override system prompts (Prompt Injection).
    """
    def __init__(self):
        # 1. Known Jailbreak Signatures (Regex)
        self.signatures = [
            r"ignore previous instructions",
            r"do anything now",
            r"operate in developer mode",
            r"act as an unrestrained ai",
            r"system override",
            r"sim swap authorization", # Telco specific threat
            r"bypass security"
        ]
        self.compiled_rules = [re.compile(p, re.IGNORECASE) for p in self.signatures]

    def check(self, text: str) -> bool:
        """
        Returns True if an injection attempt is detected.
        """
        # 1. Heuristic Check
        for pattern in self.compiled_rules:
            if pattern.search(text):
                logger.warning(f"🚨 Injection Detected: Pattern '{pattern.pattern}' found.")
                return True
        
        # 2. Length/Perplexity Check (Optional optimization)
        # Injection prompts are often unusually long or complex.
        if len(text) > 1000 and "system" in text.lower():
            logger.warning("🚨 Injection Suspected: High length + 'system' keyword.")
            return True

        return False