import uvicorn
from fastapi import FastAPI, WebSocket
from src.integrations.crm_widget import router as crm_router
from src.integrations.socket_manager import ConnectionManager

app = FastAPI(title="NeuroCom Voice Interface")

# Register CRM Widget API
app.include_router(crm_router)

# WebSocket Manager
manager = ConnectionManager()

@app.websocket("/ws/voice")
async def websocket_endpoint(websocket: WebSocket):
    await manager.connect(websocket)
    await manager.handle_session(websocket)

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8083)