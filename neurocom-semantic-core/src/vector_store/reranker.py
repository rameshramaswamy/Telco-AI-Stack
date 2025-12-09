from sentence_transformers import CrossEncoder
from src.utils.logger import get_logger
from src.utils.config_loader import load_config
import torch

logger = get_logger("Reranker")

class EnterpriseReranker:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(EnterpriseReranker, cls).__new__(cls)
            # Use a lightweight but accurate reranker optimized for MS-MARCO (Search)
            model_name = "cross-encoder/ms-marco-MiniLM-L-6-v2" 
            device = load_config().model.device
            
            logger.info(f"Loading Reranker Model: {model_name} on {device}")
            cls._instance.model = CrossEncoder(model_name, device=device)
        return cls._instance

    def rerank(self, query: str, docs: list, top_k: int = 3):
        """
        Re-scores vector search results for high precision.
        docs: List of dicts/objects containing 'text'
        """
        if not docs:
            return []

        # Prepare pairs: [("query", "doc1"), ("query", "doc2")...]
        pairs = [[query, doc.get('text')] for doc in docs]
        
        # Predict scores
        scores = self.model.predict(pairs)
        
        # Attach scores and sort
        scored_results = []
        for doc, score in zip(docs, scores):
            doc['relevance_score'] = float(score)
            scored_results.append(doc)
            
        # Sort descending by score
        scored_results.sort(key=lambda x: x['relevance_score'], reverse=True)
        
        return scored_results[:top_k]