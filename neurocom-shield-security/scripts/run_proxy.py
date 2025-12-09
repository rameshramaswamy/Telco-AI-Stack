import asyncio
from fastapi import FastAPI, Request, Depends
from fastapi.security import HTTPBearer
from pydantic import BaseModel
from src.pii_engine.presidio_wrapper import PIIProtector
from src.guardrails.nemo_engine import GuardrailsEngine
from src.guardrails.injection_defense import JailbreakDetector  
from src.guardrails.fast_toxicity import ToxicityFilter          
from src.gateway.rate_limiter import RedisRateLimiter
from src.utils.audit_logger import AuditLogger
from src.utils.logger import get_logger
from src.utils.normalizer import InputSanitizer        
from src.gateway.verdict_cache import SecurityCache 

app = FastAPI(title="NeuroCom Shield")
logger = get_logger("SecureProxy")

# Initialize Components
pii_shield = PIIProtector.get_instance()
guard = GuardrailsEngine()
limiter = RedisRateLimiter()
jailbreak_guard = JailbreakDetector() 
toxic_guard = ToxicityFilter()        
normalizer = InputSanitizer()
verdict_cache = SecurityCache()


class Payload(BaseModel):
    user_id: str
    message: str

@app.post("/secure/chat")
async def secure_chat(req: Payload, request: Request, token: str = Depends(verify_token)):
    # 1. Rate Limiting
    await limiter.check_limit(request)

    # 2. OPTIMIZATION: Input Normalization
    # We clean the text BEFORE hashing or checking
    clean_message = normalizer.normalize(req.message)

    # 3. OPTIMIZATION: Check Verdict Cache
    cached_verdict = verdict_cache.get_verdict(clean_message)
    if cached_verdict:
        if cached_verdict['status'] == 'blocked':
            logger.info("🚫 Blocked by Cache Hit")
            return {"response": cached_verdict['reason'], "status": "blocked"}
        # If cached 'safe', we could skip checks, but usually we re-run PII 
        # as PII is dynamic. We might skip Guardrails though.

    # 4. Fast Checks (Jailbreak/Toxicity) on NORMALIZED text
    if jailbreak_guard.check(clean_message):
        reason = "Security Alert: Prompt Injection."
        verdict_cache.set_verdict(clean_message, "blocked", reason)
        AuditLogger.log_adversarial(clean_message, "PROMPT_INJECTION") # Flywheel
        return {"response": reason, "status": "blocked"}
    
    if toxic_guard.is_toxic(clean_message):
        reason = "Professionalism Filter."
        verdict_cache.set_verdict(clean_message, "blocked", reason)
        AuditLogger.log_adversarial(clean_message, "TOXICITY") # Flywheel
        return {"response": reason, "status": "blocked"}

    # 5. Parallel PII & NeMo
    async def run_pii():
        return pii_shield.sanitize(clean_message)

    async def run_nemo():
        is_safe, refusal = await guard.check_input(clean_message, req.user_id)
        return is_safe, refusal

    results = await asyncio.gather(run_pii(), run_nemo())
    safe_text, (nemo_safe, refusal) = results[0], results[1]

    if not nemo_safe:
        verdict_cache.set_verdict(clean_message, "blocked", refusal)
        AuditLogger.log_adversarial(clean_message, "COMPETITOR/POLICY")
        return {"response": refusal, "status": "blocked"}

    # If we got here, input is safe
    verdict_cache.set_verdict(clean_message, "safe")

    # 6. Forward to Brain
    brain_response = "You have a 5GB limit." # Mocked
    
    return {"response": brain_response, "sanitized_input": safe_text}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8082)