import tempfile
import os

def save_temp_audio(audio_bytes):
    """Saves bytes to a temp file for Transcriber consumption."""
    fd, path = tempfile.mkstemp(suffix=".wav")
    with os.fdopen(fd, 'wb') as tmp:
        tmp.write(audio_bytes)
    return path