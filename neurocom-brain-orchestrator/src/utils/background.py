import asyncio
import functools
from src.utils.logger import get_logger

logger = get_logger("BackgroundTask")

def fire_and_forget(func):
    """
    Decorator that schedules the function to run in the background event loop.
    Returns immediately.
    """
    @functools.wraps(func)
    async def wrapper(*args, **kwargs):
        loop = asyncio.get_event_loop()
        # Create a task that runs independently of the current request context
        task = loop.create_task(func(*args, **kwargs))
        
        # Add a callback to log errors (since we won't await it)
        def callback(fut):
            try:
                fut.result()
                logger.debug(f"Background task {func.__name__} completed.")
            except Exception as e:
                logger.error(f"Background task {func.__name__} failed: {e}")
        
        task.add_done_callback(callback)
        
        # We return a standard success message immediately to the LLM
        return "Action scheduled in background."
    return wrapper