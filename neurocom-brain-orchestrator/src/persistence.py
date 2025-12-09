from contextlib import asynccontextmanager
from psycopg_pool import AsyncConnectionPool
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from src.core.config_loader import load_config
from src.utils.logger import get_logger

logger = get_logger("PersistenceLayer")

class DatabaseManager:
    _instance = None
    
    def __init__(self):
        self.config = load_config().db
        self.pool = AsyncConnectionPool(
            conninfo=self.config.url,
            min_size=self.config.pool_min,
            max_size=self.config.pool_max,
            kwargs={"autocommit": True}
        )
        self.checkpointer = None

    @classmethod
    async def get_instance(cls):
        if cls._instance is None:
            cls._instance = DatabaseManager()
            await cls._instance.initialize()
        return cls._instance

    async def initialize(self):
        """Initializes the connection pool and creates checkpoint tables."""
        logger.info("Initializing Postgres Connection Pool...")
        # Open the pool
        await self.pool.open()
        
        # Initialize Checkpointer
        # AsyncPostgresSaver manages the schema creation automatically
        self.checkpointer = AsyncPostgresSaver(self.pool)
        await self.checkpointer.setup() 
        logger.info("Persistence Layer Ready.")

    async def close(self):
        await self.pool.close()
        logger.info("Postgres Pool Closed.")

    def get_checkpointer(self):
        if not self.checkpointer:
            raise RuntimeError("DatabaseManager not initialized. Call initialize() first.")
        return self.checkpointer