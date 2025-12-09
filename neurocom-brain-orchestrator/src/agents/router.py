import numpy as np
import re
from src.utils.logger import get_logger

logger = get_logger("HybridRouter")

class SemanticRouter: # Upgrading the previous class
    def __init__(self):
        # 1. Deterministic Layer (The "Fast Path")
        # In prod, load these from a config file or Redis
        self.keyword_rules = {
            "tech_support": [
                r"error\s?\d{3}",  # Matches "Error 503", "Error 404"
                r"router", 
                r"wifi", 
                r"signal", 
                r"slow",
                r"reset"
            ],
            "billing": [
                r"bill", 
                r"invoice", 
                r"charge", 
                r"amount", 
                r"refund", 
                r"cost"
            ],
            "admin": [
                r"manager", 
                r"supervisor", 
                r"complain"
            ]
        }
        
        # 2. Probabilistic Layer (Vectors) - Mocked for independence
        self.vector_routes = {
            "billing": self._mock_embed("money expensive overage"),
            "tech_support": self._mock_embed("broken connection latency"),
            "admin": self._mock_embed("escalate angry unhappy")
        }

    def _mock_embed(self, text):
        np.random.seed(len(text)) 
        return np.random.rand(768)

    def route(self, query: str) -> str:
        # --- LAYER 1: DETERMINISTIC (Regex) ---
        query_lower = query.lower()
        for intent, patterns in self.keyword_rules.items():
            for pattern in patterns:
                if re.search(pattern, query_lower):
                    logger.info(f"🚀 Fast-Path Routing: '{pattern}' matched -> {intent}")
                    return intent

        # --- LAYER 2: PROBABILISTIC (Vectors) ---
        query_vec = self._mock_embed(query)
        best_score = -1
        best_intent = "general"
        
        for intent, vec in self.vector_routes.items():
            score = np.dot(query_vec, vec) / (np.linalg.norm(query_vec) * np.linalg.norm(vec))
            if score > best_score:
                best_score = score
                best_intent = intent
        
        # Fallback
        if best_score < 0.65:
            return "general"
            
        logger.info(f"🧠 Vector Routing: Score {best_score:.2f} -> {best_intent}")
        return best_intent