import torch
import mlflow
from peft import AutoPeftModelForCausalLM
from transformers import AutoTokenizer, TrainingArguments
from trl import DPOTrainer
from src.utils.logger import get_logger
from src.utils.config_loader import load_config

logger = get_logger("EnterpriseAligner")

class DPOAligner:
    def __init__(self, sft_adapter_path):
        self.cfg = load_config()
        self.sft_path = sft_adapter_path

    def align(self, dpo_dataset, run_name="dpo-run-001"):
        """
        DPO requires a dataset with ['prompt', 'chosen', 'rejected'] columns.
        """
        mlflow.set_tracking_uri(self.cfg.train.mlflow_tracking_uri)
        
        with mlflow.start_run(run_name=run_name):
            logger.info(f"Starting DPO Alignment on {self.sft_path}")

            # 1. Load SFT Model (Policy)
            # DPO typically needs a reference model, but with PEFT we can use the adapter efficiently
            model = AutoPeftModelForCausalLM.from_pretrained(
                self.sft_path,
                load_in_4bit=True,
                torch_dtype=torch.float16,
                is_trainable=True
            )
            tokenizer = AutoTokenizer.from_pretrained(self.sft_path)

            # 2. DPO Arguments
            args = TrainingArguments(
                output_dir=f"{self.cfg.train.output_dir}/{run_name}",
                per_device_train_batch_size=2,
                gradient_accumulation_steps=4,
                learning_rate=5e-5,
                logging_steps=10,
                max_steps=100, # Short run for alignment
                optim="paged_adamw_32bit",
                fp16=True,
                gradient_checkpointing=True,
                report_to="mlflow"
            )

            # 3. Trainer
            trainer = DPOTrainer(
                model=model,
                ref_model=None, # TRL can implicitly create ref from model copy or disable if beta is tuned
                args=args,
                beta=0.1, # Temperature of alignment
                train_dataset=dpo_dataset,
                tokenizer=tokenizer,
                max_length=1024,
                max_prompt_length=512,
            )

            trainer.train()
            
            final_path = f"{self.cfg.train.output_dir}/{run_name}/dpo_adapter"
            trainer.save_model(final_path)
            logger.info(f"✅ DPO Alignment Complete. Saved to {final_path}")
            return final_path