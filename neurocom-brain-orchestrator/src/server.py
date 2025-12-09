import uvicorn
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from langchain_core.messages import HumanMessage
from src.workflow.graph_builder import NeuroComBrain
from src.core.persistence import DatabaseManager
from src.utils.logger import get_logger

logger = get_logger("AgentServer")
brain = None # Global reference

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: Connect to DB
    global brain
    db = await DatabaseManager.get_instance()
    brain = NeuroComBrain(db)
    logger.info("🧠 Brain loaded and ready.")
    yield
    # Shutdown: Close DB
    await db.close()

app = FastAPI(title="NeuroCom Enterprise Brain", lifespan=lifespan)

class ChatRequest(BaseModel):
    user_id: str
    session_id: str
    message: str

class ApprovalRequest(BaseModel):
    session_id: str
    action: str # "approve" or "reject"

@app.post("/chat/stream")
async def chat_stream(req: ChatRequest):
    """
    Streams events from the graph (Token-by-token + Tool usage).
    """
    config = {"configurable": {"thread_id": req.session_id}}
    
    input_state = {
        "messages": [HumanMessage(content=req.message)],
        "user_id": req.user_id,
        "auth_token": "mock_token"
    }

    async def event_generator():
        try:
            async for event in brain.graph.astream_events(input_state, config=config, version="v1"):
                kind = event["event"]
                
                # Stream LLM tokens
                if kind == "on_chat_model_stream":
                    content = event["data"]["chunk"].content
                    if content:
                        yield f"data: {content}\n\n"
                
                # Stream Tool Activities
                elif kind == "on_tool_start":
                    yield f"event: tool_start\ndata: {event['name']}\n\n"
                    
        except Exception as e:
            logger.error(f"Stream error: {e}")
            yield f"event: error\ndata: {str(e)}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")

@app.get("/session/{session_id}/status")
async def get_status(session_id: str):
    """Check if session is paused for HITL."""
    config = {"configurable": {"thread_id": session_id}}
    snapshot = await brain.graph.aget_state(config)
    
    if snapshot.next and snapshot.next[0] == "admin_agent":
        return {
            "status": "paused", 
            "reason": "Waiting for Admin Approval", 
            "action_required": "process_refund"
        }
    
    return {"status": "idle"}

@app.post("/session/{session_id}/approve")
async def approve_action(req: ApprovalRequest):
    """Resume execution."""
    config = {"configurable": {"thread_id": req.session_id}}
    snapshot = await brain.graph.aget_state(config)
    
    if not snapshot.next:
        raise HTTPException(status_code=400, detail="Session not paused.")

    if req.action == "reject":
        # Inject rejection
        await brain.graph.aupdate_state(
            config, 
            {"messages": [HumanMessage(content="ADMIN ACTION: Rejected. Do not process.")]}
        )
    
    # Resume (None = continue to next node)
    result = await brain.graph.ainvoke(None, config=config)
    return {"status": "resumed", "final_output": result["messages"][-1].content}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8081)