import asyncio
from fastapi import WebSocket, WebSocketDisconnect
from starlette.websockets import WebSocketState
from src.voice.transcriber import VoiceTranscriber
from src.voice.synthesizer import VoiceSynthesizer
from src.voice.vad_buffer import VoiceActivityDetector
from src.utils.logger import get_logger
from src.utils.audio_utils import save_temp_audio

logger = get_logger("EnterpriseSocket")

class ConnectionManager:
    def __init__(self):
        self.active_connections: list[WebSocket] = []
        self.stt = VoiceTranscriber()
        self.tts = VoiceSynthesizer()

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)

    def disconnect(self, websocket: WebSocket):
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)

    async def handle_session(self, websocket: WebSocket):
        vad = VoiceActivityDetector()
        
        try:
            while websocket.application_state == WebSocketState.CONNECTED:
                # 1. Receive Binary Audio Chunk (20ms PCM)
                data = await websocket.receive_bytes()
                
                # 2. Run VAD
                is_turn_complete = vad.process_chunk(data)
                
                if is_turn_complete:
                    logger.info("Silence detected. Processing turn...")
                    # 3. Get full audio
                    full_audio = vad.get_audio()
                    temp_path = save_temp_audio(full_audio)
                    
                    # 4. Transcribe
                    user_text = self.stt.transcribe(temp_path)
                    await websocket.send_json({"type": "transcript", "content": user_text})
                    
                    # 5. Brain Processing (Mocked Streaming)
                    # In Phase 4, we use 'brain.graph.astream_events'
                    # Here we simulate an LLM stream
                    mock_llm_stream = ["Sure", ", ", "I ", "can ", "help ", "with ", "that", "."]
                    
                    # 6. Smart TTS Streaming
                    for audio_chunk in self.tts.stream_response(mock_llm_stream):
                        await websocket.send_bytes(audio_chunk)
                        await asyncio.sleep(0.01) # Jitter control

                    # Signal end of response
                    await websocket.send_json({"type": "end_of_turn"})

        except WebSocketDisconnect:
            logger.info("Client disconnected normally.")
            self.disconnect(websocket)
        except Exception as e:
            logger.error(f"Socket Error: {e}")
            self.disconnect(websocket)