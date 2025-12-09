import hashlib
import redis
import json
from src.utils.config_loader import load_config
from src.utils.logger import get_logger

logger = get_logger("VerdictCache")

class SecurityCache:
    def __init__(self):
        self.cfg = load_config()
        self.redis = redis.from_url(self.cfg.redis_url, decode_responses=True)
        self.ttl = 3600 # Cache verdicts for 1 hour

    def _hash_input(self, text: str) -> str:
        return hashlib.sha256(text.encode()).hexdigest()

    def get_verdict(self, text: str):
        """
        Returns: {'status': 'blocked'|'safe', 'reason': str} or None
        """
        key = f"sec_verdict:{self._hash_input(text)}"
        cached = self.redis.get(key)
        if cached:
            return json.loads(cached)
        return None

    def set_verdict(self, text: str, status: str, reason: str = None):
        key = f"sec_verdict:{self._hash_input(text)}"
        payload = json.dumps({"status": status, "reason": reason})
        self.redis.setex(key, self.ttl, payload)