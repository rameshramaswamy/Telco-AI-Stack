import numpy as np
# Mocking Phase 2 Embedding Engine for independence
class MockEmbedder:
    def embed_text(self, text):
        return np.random.rand(768)

class SemanticRouter:
    def __init__(self):
        self.embedder = MockEmbedder() # In prod: from neurocom_semantic_core...
        
        # Pre-computed centroids for intents
        self.routes = {
            "billing": self.embedder.embed_text("billing invoice charge cost high expensive"),
            "tech_support": self.embedder.embed_text("internet slow down broken router wifi signal"),
            "sales": self.embedder.embed_text("buy upgrade offer new plan discount")
        }

    def route(self, query: str) -> str:
        query_vec = self.embedder.embed_text(query)
        
        # Cosine Similarity
        best_score = -1
        best_intent = "general"
        
        for intent, vec in self.routes.items():
            score = np.dot(query_vec, vec) / (np.linalg.norm(query_vec) * np.linalg.norm(vec))
            if score > best_score:
                best_score = score
                best_intent = intent
        
        # Threshold check
        if best_score < 0.6: 
            return "general"
            
        return best_intent