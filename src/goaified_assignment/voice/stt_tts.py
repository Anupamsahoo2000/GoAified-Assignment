import base64
import logging

import httpx
from groq import Groq

from goaified_assignment.config import Settings

logger = logging.getLogger(__name__)


def transcribe_audio(audio_bytes: bytes, filename: str, settings: Settings) -> str:
    """Transcribe audio bytes to text using Groq Whisper."""
    if not audio_bytes:
        raise ValueError("Audio payload must not be empty.")

    client = Groq(api_key=settings.groq_api_key)
    transcription = client.audio.transcriptions.create(
        file=(filename or "audio.webm", audio_bytes),
        model=settings.stt_model,
    )
    text = getattr(transcription, "text", None)
    if text is None:
        text = str(transcription)
    return text.strip()


def synthesize_speech(
    text: str,
    settings: Settings,
) -> tuple[str | None, str | None, bool]:
    """Synthesize speech via OpenRouter TTS, returning fallback flag on error."""
    if not text or not text.strip() or not settings.openrouter_api_key:
        return None, None, True

    url = f"{settings.openrouter_base_url.rstrip('/')}/audio/speech"
    headers = {
        "Authorization": f"Bearer {settings.openrouter_api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": settings.tts_model,
        "input": text,
        "voice": "alloy",
    }

    try:
        with httpx.Client(timeout=15.0) as client:
            response = client.post(url, headers=headers, json=payload)
        if response.status_code != 200 or not response.content:
            logger.warning(
                "TTS synthesis failed with status=%s, empty_body=%s",
                response.status_code,
                not response.content,
            )
            return None, None, True

        content_type = (
            response.headers.get("content-type", "")
            .split(";")[0]
            .strip()
            .lower()
        )
        if not content_type.startswith("audio/"):
            logger.warning("TTS synthesis returned unexpected content-type: %s", content_type)
            return None, None, True

        encoded = base64.b64encode(response.content).decode("ascii")
        return encoded, content_type, False
    except Exception as exc:
        logger.warning("TTS synthesis failed with exception: %s", exc)
        return None, None, True
