import time
import redis
from fastapi import Request, HTTPException
from src.utils.logger import get_logger
from src.utils.config_loader import load_config

logger = get_logger("DistributedLimiter")

class RedisRateLimiter:
    def __init__(self):
        self.cfg = load_config()
        self.redis = redis.from_url(self.cfg.redis_url, decode_responses=True)
        self.limit = self.cfg.rate_limit_per_min

    async def check_limit(self, request: Request):
        """
        Implements Fixed Window Counter algorithm using Redis.
        """
        # Identify user: Prefer API Key, fallback to IP
        client_id = request.headers.get("X-API-Key") or request.client.host
        
        # Create a time bucket (minute precision)
        current_minute = int(time.time() // 60)
        key = f"rate_limit:{client_id}:{current_minute}"

        # Atomic Increment
        pipe = self.redis.pipeline()
        pipe.incr(key)
        pipe.expire(key, 90) # Expire after 90s to save memory
        result = pipe.execute()
        
        count = result[0]

        if count > self.limit:
            logger.warning(f"🚫 Rate Limit Exceeded for {client_id}: {count}/{self.limit}")
            raise HTTPException(
                status_code=429, 
                detail=f"Rate limit exceeded. Max {self.limit} requests per minute."
            )
            
        # Add headers for client visibility
        # Note: In FastAPI middleware, headers are added to Response, 
        # here we just pass the check.
        return True