import os
import uuid
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from dotenv import load_dotenv

load_dotenv()

from memory.episodic import init_db, get_all_sessions, get_recent_turns
from memory.semantic import get_all_facts, fact_count, delete_fact
from agent.core import chat as agent_chat

app = FastAPI(title="Memory Agent API")

init_db()


class ChatRequest(BaseModel):
    user_id: str = "default_user"
    session_id: str | None = None
    message: str


class ChatResponse(BaseModel):
    reply: str
    session_id: str
    retrieved_memories: list[dict]
    new_facts: list[str]
    memory_count: int


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    if not req.message.strip():
        raise HTTPException(400, "Message cannot be empty")

    session_id = req.session_id or str(uuid.uuid4())
    reply, memories, new_facts = agent_chat(req.user_id, session_id, req.message)

    return ChatResponse(
        reply=reply,
        session_id=session_id,
        retrieved_memories=memories,
        new_facts=new_facts,
        memory_count=fact_count(req.user_id)
    )


@app.get("/memories/{user_id}")
def get_memories(user_id: str):
    return {"facts": get_all_facts(user_id), "count": fact_count(user_id)}


@app.delete("/memories/{user_id}/{fact_id}")
def remove_memory(user_id: str, fact_id: str):
    delete_fact(user_id, fact_id)
    return {"deleted": fact_id}


@app.get("/sessions/{user_id}")
def get_sessions(user_id: str):
    return {"sessions": get_all_sessions(user_id)}


@app.get("/history/{session_id}")
def get_history(session_id: str, n: int = 20):
    return {"turns": get_recent_turns(session_id, n=n)}


@app.get("/health")
def health():
    return {"status": "ok"}


app.mount("/", StaticFiles(directory="ui", html=True), name="ui")
