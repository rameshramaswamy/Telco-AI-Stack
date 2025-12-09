import json
import hashlib
import functools
import redis.asyncio as redis
from typing import Optional
from src.core.config_loader import load_config
from src.utils.logger import get_logger

logger = get_logger("ToolCache")

class RedisCache:
    _instance = None
    
    def __init__(self):
        # We reuse the Postgres URL config or add a new Redis config
        # For this example, assuming localhost:6379
        self.redis = redis.from_url("redis://localhost:6379", decode_responses=True)

    @classmethod
    def get_instance(cls):
        if cls._instance is None:
            cls._instance = RedisCache()
        return cls._instance

def cached_tool(ttl_seconds: int = 60):
    """
    Decorator to cache tool outputs in Redis based on function arguments.
    """
    def decorator(func):
        @functools.wraps(func)
        async def wrapper(*args, **kwargs):
            # 1. Generate Cache Key
            # Combine module, function name, and sorted arguments to ensure uniqueness
            arg_str = json.dumps({"args": args, "kwargs": kwargs}, sort_keys=True)
            key_hash = hashlib.md5(arg_str.encode()).hexdigest()
            cache_key = f"tool_cache:{func.__name__}:{key_hash}"
            
            redis_client = RedisCache.get_instance().redis
            
            # 2. Check Cache
            cached_result = await redis_client.get(cache_key)
            if cached_result:
                logger.info(f"⚡ Cache Hit for {func.__name__}")
                return cached_result
            
            # 3. Execute Real Function
            result = await func(*args, **kwargs)
            
            # 4. Store in Cache
            await redis_client.setex(cache_key, ttl_seconds, result)
            return result
        return wrapper
    return decorator