import asyncio
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import psycopg
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from langchain_mcp_adapters.client import MultiServerMCPClient
from pydantic import BaseModel

from goaified_assignment.agent.graph import build_helpdesk_graph, run_agent
from goaified_assignment.config import Settings, get_settings
from goaified_assignment.rag.ingest import ingest_policies
from goaified_assignment.voice.stt_tts import synthesize_speech, transcribe_audio

PROJECT_ROOT = Path(__file__).resolve().parents[3]
STATIC_DIR = PROJECT_ROOT / "static"
POLICIES_DIR = PROJECT_ROOT / "data" / "policies"


class ChatRequest(BaseModel):
    message: str
    session_id: str | None = None


class ChatResponse(BaseModel):
    answer: str
    sources: list[str]
    blocked: bool
    guardrail_reason: str | None = None


class VoiceResponse(BaseModel):
    transcript: str
    answer: str
    sources: list[str]
    blocked: bool
    guardrail_reason: str | None = None
    audio_base64: str | None = None
    audio_mime: str | None = None
    tts_fallback: bool


class TTSRequest(BaseModel):
    text: str


class TTSResponse(BaseModel):
    audio_base64: str | None = None
    audio_mime: str | None = None
    tts_fallback: bool


def _get_app_settings(app: FastAPI) -> Settings:
    settings = getattr(app.state, "settings", None)
    if settings is None:
        settings = get_settings()
        app.state.settings = settings
    return settings


def _check_db(database_url: str) -> None:
    with psycopg.connect(database_url) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT 1 FROM policy_chunks LIMIT 1")
            cur.fetchone()


def create_app(init_lifespan: bool = True) -> FastAPI:
    """Create and configure the FastAPI application."""

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI):
        settings = get_settings()
        app_instance.state.settings = settings

        if POLICIES_DIR.exists():
            await asyncio.to_thread(
                ingest_policies,
                POLICIES_DIR,
                settings,
                force=False,
            )

        mcp_client = MultiServerMCPClient(
            {
                "helpdesk": {
                    "command": sys.executable,
                    "args": ["-m", "goaified_assignment.mcp_server.server"],
                    "transport": "stdio",
                    "env": {"DATABASE_URL": settings.database_url},
                }
            }
        )
        mcp_tools = await mcp_client.get_tools()
        app_instance.state.mcp_client = mcp_client
        app_instance.state.graph = build_helpdesk_graph(
            mcp_tools=mcp_tools,
            settings=settings,
        )
        yield

    app_instance = FastAPI(
        title="HR & IT Helpdesk Agent",
        version="0.1.0",
        lifespan=lifespan if init_lifespan else None,
    )

    @app_instance.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        index_path = STATIC_DIR / "index.html"
        if not index_path.exists():
            raise HTTPException(status_code=404, detail="UI not found.")
        return FileResponse(index_path)

    @app_instance.get("/health")
    async def health() -> JSONResponse:
        settings = _get_app_settings(app_instance)
        try:
            await asyncio.to_thread(_check_db, settings.database_url)
            return JSONResponse(status_code=200, content={"status": "ok", "db": "ok"})
        except Exception as exc:
            return JSONResponse(
                status_code=503,
                content={"status": "error", "db": "unreachable", "detail": str(exc)},
            )

    @app_instance.post("/api/chat", response_model=ChatResponse)
    async def chat(payload: ChatRequest) -> ChatResponse:
        message = payload.message.strip()
        if not message:
            raise HTTPException(status_code=400, detail="Message must not be empty.")

        graph = getattr(app_instance.state, "graph", None)
        if graph is None:
            raise HTTPException(status_code=503, detail="Agent graph is not initialized.")

        result = await run_agent(
            graph,
            message,
            payload.session_id or "default",
        )
        return ChatResponse(
            answer=result["answer"],
            sources=result.get("sources", []),
            blocked=bool(result.get("blocked", False)),
            guardrail_reason=result.get("guardrail_reason"),
        )

    @app_instance.post("/api/voice", response_model=VoiceResponse)
    async def voice(
        audio: UploadFile = File(...),
        session_id: str = Form("default"),
    ) -> VoiceResponse:
        graph = getattr(app_instance.state, "graph", None)
        if graph is None:
            raise HTTPException(status_code=503, detail="Agent graph is not initialized.")

        audio_bytes = await audio.read()
        if not audio_bytes:
            raise HTTPException(status_code=400, detail="Audio file is empty.")

        settings = _get_app_settings(app_instance)
        try:
            transcript = (
                await asyncio.to_thread(
                    transcribe_audio,
                    audio_bytes,
                    audio.filename or "audio.webm",
                    settings,
                )
            ).strip()
        except Exception as exc:
            raise HTTPException(
                status_code=502,
                detail="Speech transcription failed.",
            ) from exc
        if not transcript:
            raise HTTPException(
                status_code=400,
                detail="Could not transcribe any speech from audio.",
            )

        result = await run_agent(
            graph,
            transcript,
            session_id or "default",
        )
        audio_b64, audio_mime, tts_fallback = await asyncio.to_thread(
            synthesize_speech,
            result["answer"],
            settings,
        )
        return VoiceResponse(
            transcript=transcript,
            answer=result["answer"],
            sources=result.get("sources", []),
            blocked=bool(result.get("blocked", False)),
            guardrail_reason=result.get("guardrail_reason"),
            audio_base64=audio_b64,
            audio_mime=audio_mime,
            tts_fallback=tts_fallback,
        )

    @app_instance.post("/api/tts", response_model=TTSResponse)
    async def text_to_speech(payload: TTSRequest) -> TTSResponse:
        text = payload.text.strip()
        if not text:
            raise HTTPException(status_code=400, detail="Text must not be empty.")
        settings = _get_app_settings(app_instance)
        audio_b64, audio_mime, tts_fallback = await asyncio.to_thread(
            synthesize_speech,
            text,
            settings,
        )
        return TTSResponse(
            audio_base64=audio_b64,
            audio_mime=audio_mime,
            tts_fallback=tts_fallback,
        )

    return app_instance


app = create_app()
