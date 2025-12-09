import unittest
import asyncio
from src.workflow.enterprise_graph import EnterpriseBrain
from langchain_core.messages import HumanMessage

class TestEnterpriseFeatures(unittest.TestCase):
    
    def setUp(self):
        self.brain = EnterpriseBrain()

    def test_persistence_and_hitl(self):
        print("\n--- Testing Persistence & HITL ---")
        thread_id = "test_session_001"
        config = {"configurable": {"thread_id": thread_id}}
        
        # 1. User requests refund (Trigger HITL)
        print("User: I want a refund of $100.")
        input_state = {
            "messages": [HumanMessage(content="I want a refund of $100.")],
            "user_id": "u1", "auth_token": "x"
        }
        
        # This should stop BEFORE 'admin_agent'
        # We use invoke (not astream) for unit testing logic
        # Because of interrupt, this returns early
        result = self.brain.graph.invoke(input_state, config=config)
        
        # 2. Verify State is Paused
        snapshot = self.brain.graph.get_state(config)
        print(f"Graph Next Node: {snapshot.next}")
        self.assertEqual(snapshot.next[0], "admin_agent")
        
        # 3. Simulate Admin Approval (Resume)
        print("Admin: Approving...")
        # Continue execution
        final_res = self.brain.graph.invoke(None, config=config)
        
        # 4. Verify Output
        bot_msg = final_res["messages"][-1].content
        print(f"Agent Final Reply: {bot_msg}")
        # Note: Since we mocked the LLM, we check if the flow completed
        self.assertTrue("refund" in str(bot_msg).lower() or "processed" in str(bot_msg).lower())

if __name__ == "__main__":
    unittest.main()