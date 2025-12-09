from langgraph.graph import StateGraph, END
from langchain.agents import create_tool_calling_agent, AgentExecutor
from langchain_core.prompts import ChatPromptTemplate
from src.core.state_schema import AgentState
from src.core.llm_factory import LLMFactory
from src.core.persistence import EnterpriseMemory
from src.agents.semantic_router import SemanticRouter
from src.tools.operational_apis import OperationalTools
from src.tools.sensitive_ops import AdminTools

class EnterpriseBrain:
    def __init__(self):
        self.llm = LLMFactory.get_llm()
        self.router = SemanticRouter()
        self.memory = EnterpriseMemory.get_checkpointer()
        self.graph = self._build_graph()

    def _create_node(self, tools, system_msg):
        prompt = ChatPromptTemplate.from_messages([
            ("system", system_msg),
            ("placeholder", "{messages}"),
            ("placeholder", "{agent_scratchpad}"),
        ])
        agent = create_tool_calling_agent(self.llm, tools, prompt)
        executor = AgentExecutor(agent=agent, tools=tools, verbose=True)
        
        def node_impl(state: AgentState):
            # In LangGraph, we pass the full message history
            result = executor.invoke({"messages": state["messages"]})
            # We return ONLY the new message to append
            return {"messages": [result["output"]]}
            
        return node_impl

    def _build_graph(self):
        workflow = StateGraph(AgentState)

        # Nodes
        # 1. Billing Node (Safe)
        billing_node = self._create_node(
            [OperationalTools.check_bill_details], 
            "Billing Assistant. Help with invoices."
        )
        
        # 2. Admin Node (Sensitive - Process Refunds)
        # This node has powerful tools
        admin_node = self._create_node(
            [AdminTools.process_refund],
            "Admin Agent. You process refunds. BE CAREFUL."
        )

        workflow.add_node("billing_agent", billing_node)
        workflow.add_node("admin_agent", admin_node)

        # Conditional Logic
        def route_logic(state):
            last_msg = state["messages"][-1].content
            intent = self.router.route(last_msg)
            # Hardcoded override for demo of HITL
            if "refund" in last_msg.lower():
                return "admin_agent"
            return "billing_agent" # Default for this simplified view

        workflow.set_conditional_entry_point(
            route_logic,
            {"billing_agent": "billing_agent", "admin_agent": "admin_agent"}
        )

        workflow.add_edge("billing_agent", END)
        workflow.add_edge("admin_agent", END)


        app = workflow.compile(
            checkpointer=self.memory,
            interrupt_before=["admin_agent"] 
        )
        return app