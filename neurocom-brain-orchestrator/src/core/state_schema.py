from typing import TypedDict, Annotated, List, Union
from langchain_core.messages import BaseMessage
import operator

class AgentState(TypedDict):
    """
    The shared state of the conversation graph.
    """
    # Messages history (append-only)
    messages: Annotated[List[BaseMessage], operator.add]
    # Context data (e.g., authenticated user info)
    user_id: str
    auth_token: str
    # The next node to execute
    next_step: str
    summary: str