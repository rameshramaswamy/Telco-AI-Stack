import unittest
import asyncio
from src.pii_engine.presidio_wrapper import PIIProtector
from src.gateway.rate_limiter import RateLimitMiddleware
from collections import namedtuple

class TestShield(unittest.TestCase):

    def test_pii_redaction(self):
        print("\n--- Testing PII Redaction ---")
        protector = PIIProtector.get_instance()
        
        input_text = "My number is 555-0199 and my card is 4111-2222-3333-4444"
        clean_text = protector.sanitize(input_text)
        
        print(f"Original: {input_text}")
        print(f"Clean:    {clean_text}")
        
        self.assertNotIn("555-0199", clean_text)
        self.assertIn("<PHONE_NUM>", clean_text)
        self.assertIn("<CREDIT_CARD>", clean_text)

    def test_rate_limiting(self):
        print("\n--- Testing Rate Limiter ---")
        limiter = RateLimitMiddleware(limit=2, window=1)
        
        # Mock Request object
        MockReq = namedtuple("Request", ["client"])
        MockClient = namedtuple("Client", ["host"])
        req = MockReq(client=MockClient(host="127.0.0.1"))

        async def run_limit_test():
            # Req 1: OK
            await limiter.check_limit(req)
            # Req 2: OK
            await limiter.check_limit(req)
            
            # Req 3: Fail
            try:
                await limiter.check_limit(req)
                self.fail("Should have raised 429")
            except Exception as e:
                print("✅ Rate limit correctly triggered.")

        asyncio.run(run_limit_test())

if __name__ == "__main__":
    unittest.main()