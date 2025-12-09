import sqlite3
from langgraph.checkpoint.sqlite import SqliteSaver
from contextlib import contextmanager

class EnterpriseMemory:
    _instance = None
    
    def __init__(self, db_path="neurocom_brain.db"):
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self.checkpointer = SqliteSaver(self.conn)

    @classmethod
    def get_checkpointer(cls):
        if cls._instance is None:
            cls._instance = EnterpriseMemory()
        return cls._instance.checkpointer

    def close(self):
        self.conn.close()