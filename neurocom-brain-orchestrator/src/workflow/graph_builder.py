from langgraph.graph import StateGraph, END
from langchain.agents import create_tool_calling_agent, AgentExecutor
from langchain_core.prompts import ChatPromptTemplate
from src.core.state_schema import AgentState
from src.core.llm_factory import LLMFactory
from src.core.persistence import DatabaseManager
from src.agents.router import SemanticRouter
from src.tools.operational_apis import OperationalTools
from src.tools.sensitive_ops import AdminTools
from src.tools.feature_store import FeatureStoreTools
from langchain_core.messages import SystemMessage, RemoveMessage, HumanMessage

class NeuroComBrain:
    def __init__(self, db_manager: DatabaseManager):
        self.llm = LLMFactory.get_llm()
        self.router = SemanticRouter()
        self.checkpointer = db_manager.get_checkpointer()
        self.graph = self._build_graph()

    def _summarize_conversation(self, state: AgentState):
        """
        Node to condense history when it gets too long.
        """
        messages = state["messages"]
        summary = state.get("summary", "")
        
        # Optimization Trigger: Only summarize if > 6 messages
        if len(messages) > 6:
            logger.info("Compressing conversation history...")
            
            # Use a fast, cheap model (e.g., 8B) for summarization
            model = self.llm # In prod, use LLMFactory.get_fast_llm()
            
            prompt = f"Distill the following conversation into a concise summary, appending to the existing summary.\n\nExisting Summary: {summary}\n\nNew Lines: {messages[:-2]}"
            
            response = model.invoke([HumanMessage(content=prompt)])
            new_summary = response.content
            
            # Delete old messages to free up context window
            delete_msgs = [RemoveMessage(id=m.id) for m in messages[:-2]]
            
            return {
                "summary": new_summary, 
                "messages": delete_msgs + [SystemMessage(content=f"Summary of prior chat: {new_summary}")]
            }
        
        return {"summary": summary}

def _create_node(self, tools, system_msg):
        # OPTIMIZATION: Use FAST model for Tool Calling
        fast_llm = LLMFactory.get_llm(model_type="fast")
        
        prompt = ChatPromptTemplate.from_messages([
            ("system", system_msg),
            ("placeholder", "{messages}"),
            ("placeholder", "{agent_scratchpad}"),
        ])
        
        # The agent uses the fast model to pick tools
        agent = create_tool_calling_agent(fast_llm, tools, prompt)
        executor = AgentExecutor(agent=agent, tools=tools, verbose=True, handle_parsing_errors=True)
        
        async def node_impl(state: AgentState):
            # We must pass the full history
            result = await executor.ainvoke({"messages": state["messages"]})
            return {"messages": [result["output"]]}
            
        return node_impl

    def _build_graph(self):
        workflow = StateGraph(AgentState)

        # --- 1. Define Nodes ---
        
        # Billing Agent (Read-Only safe tools)
        billing_node = self._create_node(
            [OperationalTools.check_bill_details, FeatureStoreTools.get_next_best_offer], 
            "You are a Billing Specialist. Analyze charges and offer NBOs if the user is unhappy."
        )
        
        # Tech Agent (Device operations)
        tech_node = self._create_node(
            [OperationalTools.reset_router], 
            "You are a Network Engineer. Diagnose issues. Use reset_router only if requested."
        )
        
        # Admin Agent (Sensitive - Refunds)
        admin_node = self._create_node(
            [AdminTools.process_refund],
            "Admin Agent. You process refunds. This requires approval."
        )
        
        # General Agent (Fallback)
        general_node = self._create_node(
            [], "You are a helpful assistant. Route users if they have specific problems."
        )
        workflow.add_node("summarizer", self._summarize_conversation)
        workflow.add_node("billing_agent", billing_node)
        workflow.add_node("tech_agent", tech_node)
        workflow.add_node("admin_agent", admin_node)
        workflow.add_node("general_agent", general_node)

        # --- 2. Define Routing Logic ---
        def route_logic(state):
            last_msg = state["messages"][-1].content
            return f"{self.router.route(last_msg)}_agent"

        workflow.set_conditional_entry_point(
            route_logic,
            {
                "billing_agent": "billing_agent",
                "tech_agent": "tech_agent",
                "admin_agent": "admin_agent",
                "general_agent": "general_agent"
            }
        )

        # Logic: After every agent turn, check if we need to summarize
        # We inject this edge logic
        def should_summarize(state):
            if len(state["messages"]) > 6:
                return "summarizer"
            return END

        # --- 3. Edges ---
        workflow.add_edge("billing_agent", "summarizer")
        workflow.add_edge("summarizer", END)
        workflow.add_edge("billing_agent", END)
        workflow.add_edge("tech_agent", END)
        workflow.add_edge("admin_agent", END)
        workflow.add_edge("general_agent", END)

        # --- 4. Compilation with HITL & Persistence ---
        return workflow.compile(
            checkpointer=self.checkpointer,
            interrupt_before=["admin_agent"] # Pause before sensitive actions
        )