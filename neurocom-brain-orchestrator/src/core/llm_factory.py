from langchain_openai import ChatOpenAI
from src.core.config_loader import load_config

class LLMFactory:
    _config = load_config().llm

    @classmethod
    def get_llm(cls, temperature=0, model_type="smart"):
        """
        model_type: 
          - 'smart' (70B) for complex reasoning and final response.
          - 'fast' (8B) for tool calling and routing.
        """
        model_name = cls._config.model_name # Default 70B
        
        if model_type == "fast":
            # In vLLM, you can serve multiple models on different ports or model names
            model_name = "meta-llama/Meta-Llama-3-8B-Instruct"
        
        return ChatOpenAI(
            base_url=cls._config.base_url,
            api_key=cls._config.api_key,
            model=model_name,
            temperature=temperature
        )