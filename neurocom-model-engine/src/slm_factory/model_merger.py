import torch
import os
from peft import PeftModel
from transformers import AutoTokenizer, AutoModelForCausalLM
from src.utils.logger import get_logger
from src.utils.config_loader import load_config

logger = get_logger("ModelMerger")

class ModelExporter:
    def __init__(self):
        self.cfg = load_config()

    def merge_and_save(self, adapter_path: str, export_name: str):
        """
        Merges the LoRA adapter into the Base Model and saves a standalone artifact.
        """
        logger.info(f"Loading Base Model: {self.cfg.model.base_model}")
        
        # 1. Load Base Model (Must be FP16/BF16, not 4-bit for merging)
        base_model = AutoModelForCausalLM.from_pretrained(
            self.cfg.model.base_model,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True
        )

        # 2. Load Adapter
        logger.info(f"Loading LoRA Adapter: {adapter_path}")
        model = PeftModel.from_pretrained(base_model, adapter_path)

        # 3. Merge
        logger.info("Merging weights (This may take a moment)...")
        merged_model = model.merge_and_unload()

        # 4. Save Standalone Model
        output_path = f"models/registry/{export_name}"
        logger.info(f"Saving merged model to {output_path}")
        
        merged_model.save_pretrained(output_path)
        
        # Save Tokenizer
        tokenizer = AutoTokenizer.from_pretrained(self.cfg.model.base_model)
        tokenizer.save_pretrained(output_path)
        
        return output_path