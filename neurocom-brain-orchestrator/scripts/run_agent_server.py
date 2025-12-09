from fastapi import FastAPI
from pydantic import BaseModel
from src.workflow.graph_builder import NeuroComBrain
from langchain_core.messages import HumanMessage

app = FastAPI(title="NeuroCom Brain API")
brain = NeuroComBrain()

class ChatRequest(BaseModel):
    user_id: str
    message: str

@app.post("/chat")
async def chat(request: ChatRequest):
    state = {
        "messages": [HumanMessage(content=request.message)],
        "user_id": request.user_id,
        "auth_token": "mock_token"
    }
    
    # Run the graph and get the final response
    final_response = await brain.graph.ainvoke(state)
    return {"response": final_response["messages"][-1]}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8081)