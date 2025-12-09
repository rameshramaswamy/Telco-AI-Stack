import json
import time
from src.utils.config_loader import load_config
import hashlib


class AuditLogger:
    _instance = None
    
    def __init__(self):
        self.path = load_config().audit_log_path
        self.adversarial_path = "/var/log/neurocom/adversarial_dataset.jsonl"

    @classmethod
    def log_event(cls, user_id, action, status, details):
        """
        Appends a structured JSON log.
        """
        event = {
            "timestamp": time.time(),
            "user_id": user_id,
            "action": action, # e.g., "CHAT_REQUEST", "PII_REDACTION"
            "status": status, # "ALLOWED", "BLOCKED", "FLAGGED"
            "details": details # e.g., "Blocked by Competitor Policy"
        }
        
        # In Prod: Write to Filebeat/Fluentd path or AWS CloudWatch
        # Here: Print to stdout/file mock
        print(f"AUDIT_LOG: {json.dumps(event)}")

    @staticmethod
    def _hash_pii(value: str) -> str:
        """One-way hash for user IDs in logs"""
        return hashlib.sha256(value.encode()).hexdigest()[:16]

    @classmethod
    def log_event(cls, user_id, action, status, details):
        event = {
            "timestamp": time.time(),
            "hashed_user_id": cls._hash_pii(user_id), # <--- OPTIMIZATION
            "action": action,
            "status": status,
            "details": details 
        }
        
        # Log to file/stdout
        print(f"AUDIT_LOG: {json.dumps(event)}")

    @classmethod
    def log_adversarial(cls, text, reason):
        """
        Saves blocked inputs to a dataset for future Fine-Tuning/Red-Teaming.
        """
        entry = {
            "timestamp": time.time(),
            "input_text": text,
            "blocked_reason": reason,
            "label": "unsafe" # Auto-label for DPO training
        }
        
        # Append to dataset file
        with open("/var/log/neurocom/adversarial_dataset.jsonl", "a") as f:
            f.write(json.dumps(entry) + "\n")