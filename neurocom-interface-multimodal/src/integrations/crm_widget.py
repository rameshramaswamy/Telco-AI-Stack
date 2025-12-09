from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

router = APIRouter()

class CRMContext(BaseModel):
    crm_id: str
    agent_id: str
    current_screen: str # e.g. "Billing_Page"

@router.post("/crm/copilot/context")
async def get_copilot_insight(ctx: CRMContext):
    """
    Called by the Salesforce JS Widget. 
    Returns the "Next Best Action" or Summary based on the screen context.
    """
    # Mock Logic - In prod this queries Phase 1 Feature Store
    if ctx.current_screen == "Billing_Page":
        return {
            "insight": "Customer has 3 recent overage charges.",
            "suggestion": "Offer 'Unlimited Data Booster' (Campaign #402).",
            "churn_risk": "Medium"
        }
    elif ctx.current_screen == "Technical_Support":
        return {
            "insight": "Cell Tower #993 down in user's home area.",
            "suggestion": "Apologize for outage. ETA 2 hours.",
            "churn_risk": "High"
        }
    
    return {"insight": "No active alerts.", "suggestion": "Check satisfaction."}