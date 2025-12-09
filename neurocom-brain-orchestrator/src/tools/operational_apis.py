import asyncio
from langchain.tools import tool
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
import httpx
import json
from src.utils.logger import get_logger
from src.utils.tool_cache import cached_tool
from src.utils.background import fire_and_forget

logger = get_logger("OperationalTools")

class OperationalTools:

    @staticmethod
    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
    async def _safe_api_call(url: str, params: dict):
        """Helper for robust API calls with retry logic."""
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.get(url, params=params)
            resp.raise_for_status()
            return resp.json()

    @tool("check_bill_details")
    @cached_tool(ttl_seconds=300) # Cache billing data for 5 minutes
    async def check_bill_details(user_id: str):
        """
        Retrieves detailed billing line items from the BSS.
        Useful for explaining 'Why is my bill high?'.
        """
        try:
            # In prod: await OperationalTools._safe_api_call(f"{BSS_URL}/bills/{user_id}", {})
            
            # Mock Success Response
            bill = {
                "user_id": user_id,
                "total_amount": 120.00,
                "breakdown": [
                    {"item": "Base Plan", "cost": 50.00},
                    {"item": "International Roaming (USA)", "cost": 60.00},
                    {"item": "Netflix Add-on", "cost": 10.00}
                ],
                "alert": "High Roaming Usage detected."
            }
            return json.dumps(bill)
        except Exception as e:
            logger.error(f"Failed to fetch bill for {user_id}: {e}")
            return json.dumps({"error": "Billing System Unavailable. Please escalate to Tier 2."})

    @tool("check_network_status")
    @cached_tool(ttl_seconds=60) 
    async def reset_router(user_id: str, device_id: str = "primary"):
        """
        Triggers a remote reset of the user's home router via TR-069.
        Use for 'Internet slow' or 'No connection' complaints.
        """
        logger.info(f"Initiating Router Reset for {user_id}...")
        return json.dumps({"status": "Success", "message": "Signal sent. Rebooting in 30s."})
    
    @tool("send_transcript_email")
    @fire_and_forget  # <--- Optimization Applied
    async def send_transcript_email(user_id: str, email: str):
        """
        Sends the chat transcript to the user via email.
        Always returns 'Action scheduled' immediately.
        """
        # Simulate slow SMTP server
        logger.info(f"Email task started for {email}...")
        await asyncio.sleep(5) # Simulating 5 second delay
        logger.info(f"Email sent to {email}!")
        return "Email Sent"