from langchain.tools import tool
import json

class AdminTools:
    
    @tool("process_refund")
    def process_refund(user_id: str, amount: float, reason: str):
        """
        Process a billing refund. 
        REQUIRES HUMAN APPROVAL for amounts > $50.
        """
        # In a real graph, the logic checks the amount. 
        # If > 50, the graph pauses before calling this, or this tool returns a "Pending Approval" status.
        return json.dumps({
            "status": "Processed", 
            "amount": amount, 
            "transaction_id": "TXN_9999"
        })

    @tool("provision_static_ip")
    def provision_static_ip(user_id: str):
        """
        Allocates a static IP address. Irreversible operation.
        """
        return json.dumps({"ip": "192.168.1.100", "status": "Active"})