import httpx
import json
from src.utils.logger import get_logger
from src.llm_serving.prompt_templates import PromptManager

logger = get_logger("AsyncTelcoGPT")

class TelcoGPTClient:
    def __init__(self, vllm_url="http://localhost:8000/v1"):
        self.base_url = vllm_url
        self.headers = {"Content-Type": "application/json"}
        # Async HTTP client for high concurrency
        self.client = httpx.AsyncClient(timeout=30.0)

    async def generate_response(self, query: str, context: str, domain: str = "general"):
        """
        Dynamically selects the LoRA adapter based on the domain.
        domain: 'netops', 'sales', or 'general'
        """
        # Select Adapter
        lora_name = None
        if domain == "netops":
            lora_name = "netops-slm"
            prompt = PromptManager.render_netops(query, context)
        elif domain == "sales":
            lora_name = "sales-slm"
            prompt = PromptManager.render_sales(query, context, offers=[])
        else:
            prompt = f"Context: {context}\nQuery: {query}"

        payload = {
            "model": "meta-llama/Meta-Llama-3-70B-Instruct", # Base Model Name
            "prompt": prompt,
            "max_tokens": 512,
            "temperature": 0.1,
            # OPTIMIZATION: Request specific LoRA adapter
            "lora_name": lora_name 
        }

        try:
            # 3. Async Request
            response = await self.client.post(
                f"{self.base_url}/completions", 
                json=payload
            )
            response.raise_for_status()
            
            result = response.json()
            return result['choices'][0]['text'].strip()

        except httpx.HTTPError as e:
            logger.error(f"Inference Error: {e}")
            return "Error: AI Service Unavailable. Please check manual logs."

    async def close(self):
        await self.client.aclose()