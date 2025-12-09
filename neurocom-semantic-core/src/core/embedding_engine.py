from sentence_transformers import SentenceTransformer
from src.utils.config_loader import load_config
from src.utils.logger import get_logger
import torch
from src.core.cache_manager import VectorCache

logger = get_logger("EmbeddingEngine")

class EmbeddingEngine:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(EmbeddingEngine, cls).__new__(cls)
            cls._instance.config = load_config().model
            cls._instance._load_model()
            cls._instance.cache = VectorCache()
        return cls._instance

    def _load_model(self):
        try:
            device = self.config.device
            if device == "cuda" and not torch.cuda.is_available():
                logger.warning("CUDA requested but not available. Fallback to CPU.")
                device = "cpu"
                
            logger.info(f"Loading Model {self.config.name} on {device}...")
            self.model = SentenceTransformer(self.config.name, device=device)
            # Optimize for inference
            self.model.eval()
        except Exception as e:
            logger.critical(f"Failed to load embedding model: {e}")
            raise

    def embed_text(self, text: str) -> list:
        # 1. Check Cache
        cached_vec = self.cache.get_vector(text)
        if cached_vec:
            return cached_vec

        # 2. Compute if Miss
        vector = self.model.encode(text, normalize_embeddings=True).tolist()
        
        # 3. Store in Cache
        self.cache.set_vector(text, vector)
        return vector

    def embed_batch(self, texts: list) -> list:
        """
        Embeds a list of texts with automatic batching.
        """
        if not texts:
            return []
        try:
            # normalize_embeddings=True is crucial for Cosine Similarity
            embeddings = self.model.encode(
                texts, 
                batch_size=self.config.batch_size, 
                show_progress_bar=False, 
                normalize_embeddings=True
            )
            return embeddings.tolist()
        except Exception as e:
            logger.error(f"Embedding generation failed: {e}")
            raise