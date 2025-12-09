import os
from nemoguardrails import LLMRails, RailsConfig
from src.utils.logger import get_logger
from src.utils.config_loader import load_config
from src.utils.audit_logger import AuditLogger

logger = get_logger("NeMoGuard")

class GuardrailsEngine:
    def __init__(self):
        config_path = os.path.join(os.path.dirname(__file__), "../../config")
        self.config = RailsConfig.from_path(config_path)
        self.rails = LLMRails(self.config)
        self.settings = load_config()

    async def check_input(self, user_input: str, user_id: str = "unknown"):
        try:
            response = await self.rails.generate_async(messages=[{
                "role": "user",
                "content": user_input
            }])
            
            violation = "NeuroCom" in response and "cannot comment" in response

            if violation:
                AuditLogger.log_event(user_id, "GUARDRAIL_CHECK", "FLAGGED", "Competitor Mention")
                
                # SHADOW MODE LOGIC
                if self.settings.enable_shadow_mode:
                    logger.info("⚠️ Violation detected but ALLOWED (Shadow Mode active)")
                    return True, None
                else:
                    logger.info("⛔ Violation detected and BLOCKED")
                    return False, response
            
            return True, None
            
        except Exception as e:
            logger.error(f"Guardrail Error: {e}")
            # Fail Closed in Prod
            return False, "Security Check Failed"

    async def fact_check(self, context: str, llm_response: str) -> bool:
        """
        Self-Correction Loop: Checks if the LLM response contradicts the Context.
        """
        # Simple hallucination check prompt
        check_prompt = f"""
        Context: {context}
        Statement: {llm_response}
        
        Does the Statement contradict the Context? Answer YES or NO.
        """
        # In prod, call a small entailment model. 
        # Here we mock the behavior.
        if "unlimited" in llm_response.lower() and "5GB limit" in context.lower():
            logger.warning("🤥 Hallucination detected: Claimed unlimited data vs 5GB context.")
            return False
            
        return True