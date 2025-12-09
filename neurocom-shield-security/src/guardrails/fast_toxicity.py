from transformers import pipeline
from src.utils.logger import get_logger
import torch
import os

logger = get_logger("FastToxicity")

class ToxicityFilter:
    _instance = None

    def __new__(cls):
        """
        Singleton pattern to ensure the heavy BERT model is only loaded once.
        """
        if cls._instance is None:
            cls._instance = super(ToxicityFilter, cls).__new__(cls)
            cls._instance._initialize_model()
        return cls._instance

    def _initialize_model(self):
        """
        Loads 'unitary/toxic-bert' optimized for CPU inference.
        This model detects: toxic, severe_toxic, obscene, threat, insult, identity_hate.
        """
        logger.info("Initializing Toxicity Detection Engine (unitary/toxic-bert)...")
        try:
            # Check for GPU availability, but default to CPU for guardrails
            # to prevent VRAM fragmentation on the main inference server.
            device = 0 if torch.cuda.is_available() and os.getenv("USE_GPU_FOR_GUARDRAILS") == "true" else -1
            
            self.pipe = pipeline(
                "text-classification",
                model="unitary/toxic-bert", 
                tokenizer="unitary/toxic-bert",
                top_k=None, # Return scores for ALL categories
                device=device
            )
            
            # Enterprise thresholds (Strictness level)
            self.thresholds = {
                'toxic': 0.80,          # High threshold (allow mild frustration)
                'severe_toxic': 0.50,   # Low threshold (zero tolerance)
                'obscene': 0.95,        # Very high (allow some colloquialisms)
                'threat': 0.50,         # Zero tolerance
                'insult': 0.80,         # High threshold
                'identity_hate': 0.50   # Zero tolerance
            }
            logger.info("✅ Toxicity Model Loaded Successfully.")
            
        except Exception as e:
            logger.critical(f"FATAL: Failed to load Toxicity Model. Guardrail is compromised. Error: {e}")
            self.pipe = None

    def is_toxic(self, text: str) -> bool:
        """
        Analyzes text and returns True if any category exceeds its configured threshold.
        """
        if not self.pipe:
            logger.error("Toxicity model inactive. Allowing request (Fail Open) to prevent service outage.")
            return False

        if not text or len(text.strip()) == 0:
            return False

        try:
            # Run Inference
            # results is a list of lists (batch size 1) -> [[{'label': 'toxic', 'score': 0.9}, ...]]
            results = self.pipe(text)[0]
            
            violation_found = False
            violations = []

            for category in results:
                label = category['label']
                score = category['score']
                
                # Check specific threshold for this category
                limit = self.thresholds.get(label, 1.0) # Default to 1.0 (ignore) if unknown
                
                if score > limit:
                    violations.append(f"{label}({score:.2f})")
                    violation_found = True

            if violation_found:
                logger.warning(f"🚫 Content Blocked: {', '.join(violations)} | Input: {text[:50]}...")
                return True
            
            return False

        except Exception as e:
            logger.error(f"Error during toxicity inference: {e}")
            # Fail Open for stability, or Fail Closed for security depending on policy
            return False