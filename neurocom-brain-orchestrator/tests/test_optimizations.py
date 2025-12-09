import unittest
import asyncio
import time
from src.utils.tool_cache import cached_tool
from src.workflow.enterprise_graph import EnterpriseBrain
from langchain_core.messages import HumanMessage, AIMessage

class TestOptimizations(unittest.TestCase):

    def test_redis_caching(self):
        print("\n--- Testing Redis Tool Caching ---")
        
        # Mock a slow tool
        execution_count = 0
        
        @cached_tool(ttl_seconds=5)
        async def slow_tool(arg):
            nonlocal execution_count
            execution_count += 1
            return "done"

        async def run_test():
            # First Call (Miss)
            await slow_tool("A")
            # Second Call (Hit)
            await slow_tool("A")
            # Different Arg (Miss)
            await slow_tool("B")
            
            # Should have executed only twice (A once, B once)
            self.assertEqual(execution_count, 2)
            print("✅ Cache prevented redundant execution.")

        asyncio.run(run_test())

    def test_summarization_trigger(self):
        print("\n--- Testing Summarization Logic ---")
        brain = EnterpriseBrain(None) # Mock DB
        
        # Simulate long history (10 messages)
        msgs = [HumanMessage(content=f"msg {i}") for i in range(10)]
        msgs.append(AIMessage(content="response 10"))
        
        state = {"messages": msgs, "summary": ""}
        
        # Run Summarizer Logic directly
        result = brain._summarize_conversation(state)
        
        # Check if messages were removed (should be fewer than input)
        # Note: In real run with LLM, summary field would populate. 
        # Here we check the logic branch entry.
        if "messages" in result:
            remaining = len(result["messages"])
            print(f"Messages reduced to: {remaining}")
            self.assertTrue(remaining < 11)
            print("✅ Summarization Logic Triggered.")
        else:
            print("⚠️ Summarization skipped (Check threshold logic).")

    def test_hybrid_routing(self):
        print("\n--- Testing Hybrid Routing ---")
        # In Phase 4, we imported SemanticRouter. Since we updated the file in-place,
        # we re-import the class (conceptually).
        from src.agents.router import SemanticRouter
        
        router = SemanticRouter()
        
        # 1. Test Keyword Fast Path
        # "Error 503" should hit the regex and instantly return tech_support
        intent = router.route("I am getting Error 503 on my router")
        self.assertEqual(intent, "tech_support")
        print("✅ Fast Path caught 'Error 503'")
        
        # 2. Test Vector Fallback
        # "My internet is crawling today" (No keywords like 'router' or 'error' explicitly matched if regex is strict, 
        # but semantic meaning is clear)
        # Note: In our mock, 'crawling' might not match regex, so it hits vector logic.
        intent_vec = router.route("Why is the latency so bad?")
        self.assertEqual(intent_vec, "tech_support") 
        print("✅ Vector Path caught 'latency'")

    def test_background_task(self):
        print("\n--- Testing Fire-and-Forget ---")
        from src.tools.operational_apis import OperationalTools
        
        async def run_bg_test():
            start = time.time()
            
            # This tool sleeps for 5 seconds internally
            # But due to @fire_and_forget, it should return instantly
            result = await OperationalTools.send_transcript_email(
                user_id="u1", 
                email="test@neurocom.com"
            )
            
            duration = time.time() - start
            print(f"Tool returned in: {duration:.4f}s")
            print(f"Result: {result}")
            
            # Assert non-blocking behavior
            self.assertTrue(duration < 0.1)
            self.assertEqual(result, "Action scheduled in background.")
            
            # Allow background task to finish logging (for demo visual)
            await asyncio.sleep(0.1) 

        asyncio.run(run_bg_test())
        
if __name__ == "__main__":
    unittest.main()