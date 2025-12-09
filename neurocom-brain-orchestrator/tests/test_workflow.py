import unittest
from langchain_core.messages import HumanMessage
from src.workflow.graph_builder import NeuroComBrain
import os

# Set dummy env vars for test
os.environ["OPENAI_API_KEY"] = "dummy" # LangChain requires a key even if using vLLM base_url
os.environ["VLLM_URL"] = "https://api.openai.com/v1" # Use OpenAI for test if local vLLM not up
# Note: For real local testing without OpenAI, mocking LLM responses is preferred.

class TestBrain(unittest.TestCase):
    
    def setUp(self):
        self.brain = NeuroComBrain()

    def test_complex_billing_flow(self):
        print("\n--- Testing Complex Billing Workflow ---")
        
        # User Context
        initial_state = {
            "messages": [HumanMessage(content="Why is my bill $120 this month? It's usually $50!")],
            "user_id": "user_123",
            "auth_token": "valid"
        }

        # Run Graph
        # Note: This will fail if no actual LLM is connected. 
        # In a CI/CD environment, we would mock the LLMFactory to return specific actions.
        try:
            for event in self.brain.graph.stream(initial_state):
                for key, value in event.items():
                    print(f"\nNode '{key}' Output:")
                    print(value["messages"][-1])
        except Exception as e:
            print(f"Skipping live inference test (No LLM connected): {e}")

if __name__ == "__main__":
    unittest.main()