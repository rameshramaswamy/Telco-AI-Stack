import unittest
import os
from src.predictive.churn_trainer import ChurnModelFactory
from src.llm_serving.rag_wrapper import TelcoGPT

class TestModelEngine(unittest.TestCase):

    def test_churn_training_flow(self):
        print("\n--- Testing Churn Model Training ---")
        trainer = ChurnModelFactory(model_path="test_models/churn_test.json")
        trainer.train()
        self.assertTrue(os.path.exists("test_models/churn_test.json"))

    def test_telcogpt_rag_flow(self):
        print("\n--- Testing TelcoGPT RAG Flow ---")
        client = TelcoGPT()
        response = client.generate_response("How do I fix Error 503?", use_rag=True)
        print(f"Agent Response: {response}")
        self.assertIn("Gateway", response)

if __name__ == "__main__":
    unittest.main()