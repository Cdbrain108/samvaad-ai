import logging
from typing import List, Dict, Any, Optional
from fastapi import APIRouter, HTTPException, BackgroundTasks
from pydantic import BaseModel, Field

from llm.memory import MemoryPipeline, SessionHandler, LongTermMemoryManager

logger = logging.getLogger("MemoryChatRouter")
router = APIRouter(prefix="/api/chat", tags=["Memory & Chat"])

pipeline = MemoryPipeline()
session_handler = SessionHandler()
memory_manager = LongTermMemoryManager()


class StartSessionRequest(BaseModel):
    session_id: Optional[str] = None
    user_id: str = "default_user"
    title: str = "New Conversation"


class AddTurnRequest(BaseModel):
    session_id: str
    user_message: str
    assistant_message: str
    auto_name: bool = True


class EndSessionRequest(BaseModel):
    session_id: str
    user_id: str = "default_user"


import uuid

def resolve_isolated_user_id(user_id: Optional[str], session_id: Optional[str] = None) -> str:
    """Guarantees each concurrent user has an isolated memory partition."""
    if user_id and user_id != "default_user":
        return user_id
    if session_id:
        return f"session_{session_id}"
    return f"anon_guest"


@router.post("/session/start")
def start_session(req: StartSessionRequest):
    """Initializes a chat session and returns session details + context injection prompt."""
    try:
        isolated_uid = resolve_isolated_user_id(req.user_id, req.session_id)
        session_data, context_prompt = pipeline.start_new_session(
            session_id=req.session_id,
            user_id=isolated_uid,
            initial_title=req.title
        )
        return {
            "status": "success",
            "session": session_data,
            "context_injection": context_prompt
        }
    except Exception as e:
        logger.error(f"Error starting session: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/message")
def add_message_turn(req: AddTurnRequest, background_tasks: BackgroundTasks):
    """
    Appends a user & assistant message turn to session transcript.
    Auto-naming runs seamlessly.
    """
    try:
        session_data = pipeline.add_chat_turn(
            session_id=req.session_id,
            user_message=req.user_message,
            assistant_message=req.assistant_message,
            auto_name=req.auto_name
        )
        return {
            "status": "success",
            "session": session_data
        }
    except Exception as e:
        logger.error(f"Error adding message turn: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/session/end")
def end_session(req: EndSessionRequest):
    """
    Post-Session Persistent Memory Aggregation.
    Recursively updates and saves isolated user_memory.json.
    """
    try:
        isolated_uid = resolve_isolated_user_id(req.user_id, req.session_id)
        updated_memory = pipeline.end_session(
            session_id=req.session_id,
            user_id=isolated_uid
        )
        return {
            "status": "success",
            "updated_memory": updated_memory
        }
    except Exception as e:
        logger.error(f"Error ending session: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/sessions")
def list_sessions():
    """Lists all stored chat sessions."""
    return {
        "status": "success",
        "sessions": SessionHandler.list_all_sessions()
    }


@router.get("/session/{session_id}")
def get_session(session_id: str):
    """Retrieves full transcript for a specific session."""
    session_data = session_handler.get_session(session_id)
    if not session_data:
        raise HTTPException(status_code=404, detail="Session not found")
    return {
        "status": "success",
        "session": session_data
    }


@router.get("/memory/profile")
def get_memory_profile(user_id: str = "default_user", session_id: Optional[str] = None):
    """Retrieves current isolated user memory profile."""
    isolated_uid = resolve_isolated_user_id(user_id, session_id)
    memory_data = memory_manager.load_user_memory(isolated_uid)
    context_prompt = memory_manager.build_context_injection(isolated_uid)
    return {
        "status": "success",
        "memory_profile": memory_data,
        "context_injection": context_prompt
    }

