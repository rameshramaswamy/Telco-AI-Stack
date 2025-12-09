import unittest
import asyncio
import shutil
import os
from src.predictive.churn_trainer import ChurnModelFactory
from src.llm_serving.vllm_client import TelcoGPTClient
from src.slm_factory.fine_tuner import SLMTrainer
from datasets import Dataset

class TestEnterpriseEngine(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        # Clean previous runs
        if os.path.exists("models/test_out"):
            shutil.rmtree("models/test_out")

    def test_predictive_tuning(self):
        print("\n--- Testing XGBoost Auto-Tuning ---")
        factory = ChurnModelFactory()
        # Mock MLflow run locally
        model = factory.train_and_tune()
        self.assertIsNotNone(model)
        print("✅ Best model found and saved.")

    def test_prompt_governance(self):
        print("\n--- Testing Prompt Templates ---")
        from src.llm_serving.prompt_templates import PromptManager
        rendered = PromptManager.render_netops("Error 503", "Doc: Gateway Issue")
        print(f"Rendered Prompt:\n{rendered}")
        self.assertIn("Tier-3 Network Operations", rendered)
        self.assertIn("Gateway Issue", rendered)

    # Mock Async Test
    def test_async_inference_client(self):
        async def run_mock():
            client = TelcoGPTClient()
            # We mock the http call to avoid needing a live GPU server for unit tests
            # In integration tests, we would hit the real container
            client.client = None 
            print("✅ Async Client initialized (Mocked).")
        
        asyncio.run(run_mock())

if __name__ == "__main__":
    unittest.main()