import redis
import json
import hashlib
from typing import List, Optional
from src.utils.logger import get_logger

logger = get_logger("SemanticCache")

class VectorCache:
    def __init__(self, host='localhost', port=6379, ttl=3600):
        # In prod, get host/port from config
        self.client = redis.Redis(host=host, port=port, decode_responses=True)
        self.ttl = ttl

    def _hash_text(self, text: str) -> str:
        """Create a deterministic hash of the input text."""
        return hashlib.sha256(text.encode()).hexdigest()

    def get_vector(self, text: str) -> Optional[List[float]]:
        key = f"vec:{self._hash_text(text)}"
        data = self.client.get(key)
        if data:
            logger.debug(f"Cache Hit for: {text[:20]}...")
            return json.loads(data)
        return None

    def set_vector(self, text: str, vector: List[float]):
        key = f"vec:{self._hash_text(text)}"
        # Store as JSON string
        self.client.setex(key, self.ttl, json.dumps(vector))