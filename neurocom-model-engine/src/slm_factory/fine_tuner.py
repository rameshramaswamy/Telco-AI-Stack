import torch
import mlflow
from transformers import (
    AutoTokenizer, 
    AutoModelForCausalLM, 
    BitsAndBytesConfig, 
    TrainingArguments
)
from peft import (
    LoraConfig, 
    get_peft_model, 
    prepare_model_for_kbit_training, 
    TaskType
)
from trl import SFTTrainer
from src.utils.logger import get_logger
from src.utils.config_loader import load_config

logger = get_logger("EnterpriseFineTuner")

class SLMTrainer:
    def __init__(self):
        self.cfg = load_config()
        self.tokenizer = AutoTokenizer.from_pretrained(self.cfg.model.base_model)
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "right" # Important for fp16 training

    def _get_bnb_config(self):
        """Production 4-bit Quantization Config"""
        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4", # Normal Float 4 (SOTA for QLoRA)
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )

    def train(self, dataset, dataset_val=None, run_name="slm-run-001"):
        """
        Executes tracked training run.
        """
        mlflow.set_tracking_uri(self.cfg.train.mlflow_tracking_uri)
        mlflow.set_experiment(self.cfg.train.experiment_name)

        with mlflow.start_run(run_name=run_name):
            logger.info(f"Starting Training Run: {run_name}")
            
            # 1. Load Base Model
            model = AutoModelForCausalLM.from_pretrained(
                self.cfg.model.base_model,
                quantization_config=self._get_bnb_config(),
                device_map="auto",
                trust_remote_code=True,
                use_cache=False # Disable KV cache for training to save VRAM
            )
            model = prepare_model_for_kbit_training(model)

            # 2. Configure LoRA
            peft_config = LoraConfig(
                r=self.cfg.model.lora_rank,
                lora_alpha=self.cfg.model.lora_alpha,
                lora_dropout=0.05,
                bias="none",
                task_type=TaskType.CAUSAL_LM,
                target_modules="all-linear", # Targets all linear layers (Better than just q/v)
            )
            model = get_peft_model(model, peft_config)
            
            # Log params
            mlflow.log_params(self.cfg.model.model_dump())
            model.print_trainable_parameters()

            # 3. Training Arguments
            args = TrainingArguments(
                output_dir=f"{self.cfg.train.output_dir}/{run_name}",
                num_train_epochs=self.cfg.model.epochs,
                per_device_train_batch_size=self.cfg.model.batch_size,
                gradient_accumulation_steps=4,
                gradient_checkpointing=True, # Critical for saving VRAM
                optim="paged_adamw_8bit",
                logging_steps=10,
                save_strategy="epoch",
                evaluation_strategy="epoch" if dataset_val else "no",
                learning_rate=self.cfg.model.learning_rate,
                fp16=True,
                report_to="mlflow"
            )

            # 4. Trainer (OPTIMIZED)
            trainer = SFTTrainer(
                model=model,
                train_dataset=dataset,
                eval_dataset=dataset_val,
                peft_config=peft_config,
                dataset_text_field="text",
                max_seq_length=2048,
                tokenizer=self.tokenizer,
                args=args,
                # --- OPTIMIZATION 1: NEFTune ---
                # Adds uniform noise to embeddings to improve generalization
                neftune_noise_alpha=5, 
            )

            trainer.train()
            
            # 5. Save Artifacts
            final_path = f"{self.cfg.train.output_dir}/{run_name}/final_adapter"
            trainer.model.save_pretrained(final_path)
            self.tokenizer.save_pretrained(final_path)
            
            logger.info(f"✅ Training Complete. Adapter saved to {final_path}")
            return final_path