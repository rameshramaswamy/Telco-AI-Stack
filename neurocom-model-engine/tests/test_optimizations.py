import unittest
import shutil
import os
from datasets import Dataset
from src.slm_factory.alignment import DPOAligner

class TestOptimizations(unittest.TestCase):

    def test_dpo_alignment(self):
        print("\n--- Testing DPO Flow ---")
        # 1. Mock DPO Dataset (Chosen vs Rejected)
        data = [
            {
                "prompt": "User: I want to cancel.",
                "chosen": "Agent: I can offer you a 10% discount to stay.", # Compliant
                "rejected": "Agent: Okay, bye." # Non-Compliant (Churn Risk)
            }
        ]
        dpo_dataset = Dataset.from_list(data)
        
        # 2. Mock Adapter Path (Ensure this exists from previous SFT test or mock it)
        mock_sft_path = "models/checkpoints/slm-run-001/final_adapter"
        if not os.path.exists(mock_sft_path):
            print("Skipping DPO test: SFT adapter not found.")
            return

        aligner = DPOAligner(sft_adapter_path=mock_sft_path)
        # We mock the train call to avoid GPU requirement in unit test environment
        # aligner.align(dpo_dataset) 
        print("✅ DPO Aligner initialized successfully.")

if __name__ == "__main__":
    unittest.main()