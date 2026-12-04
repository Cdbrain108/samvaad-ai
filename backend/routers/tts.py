import logging
from typing import Optional
from fastapi import APIRouter, HTTPException, Response
from pydantic import BaseModel, Field
from backend.services.tts_engine import (
    synthesize_guru_speech,
    DEFAULT_RATE,
    DEFAULT_PITCH,
    DEFAULT_VOICE,
)

logger = logging.getLogger("TTSRouter")
router = APIRouter(prefix="/api/tts", tags=["Text-to-Speech"])


class TTSRequest(BaseModel):
    text: str = Field(min_length=1, max_length=5000, description="Hindi / Sanskrit text to synthesize")
    rate: Optional[str] = Field(default=DEFAULT_RATE, description="Speech rate adjustment, e.g. -13%")
    pitch: Optional[str] = Field(default=DEFAULT_PITCH, description="Speech pitch adjustment, e.g. -2Hz")
    apply_softener: Optional[bool] = Field(default=True, description="Apply warm EQ and gentle acoustic softening")
    clone_url: Optional[str] = Field(default=None, description="Optional custom Chatterbox voice clone server URL")


@router.post("/generate")
async def generate_speech_endpoint(req: TTSRequest):
    """
    Synthesize high-fidelity, calm spiritual discourse audio for Pujya Maharaj Ji / Guru response.
    Returns direct audio stream (audio/wav or audio/mpeg) for instant browser playback.
    """
    try:
        audio_bytes = await synthesize_guru_speech(
            text=req.text,
            rate=req.rate or DEFAULT_RATE,
            pitch=req.pitch or DEFAULT_PITCH,
            apply_softener=req.apply_softener if req.apply_softener is not None else True,
            clone_url=req.clone_url,
        )
        media_type = "audio/wav" if (req.apply_softener or req.clone_url) else "audio/mpeg"
        return Response(
            content=audio_bytes,
            media_type=media_type,
            headers={
                "Cache-Control": "public, max-age=3600",
                "Content-Disposition": "inline; filename=guru_discourse.wav",
            },
        )
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        logger.error(f"TTS synthesis failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"TTS synthesis failed: {str(e)}")


@router.get("/status")
def tts_status():
    return {
        "status": "ready",
        "engine": "Neural High-Fidelity Guru TTS",
        "default_voice": DEFAULT_VOICE,
        "default_rate": DEFAULT_RATE,
        "default_pitch": DEFAULT_PITCH,
        "acoustic_softener": "active",
    }
