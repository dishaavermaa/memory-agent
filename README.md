# Memory Agent

An AI assistant with long-term memory that persists across sessions. Uses a two-layer memory architecture: episodic (SQLite) for conversation history, and semantic (ChromaDB + OpenAI embeddings) for distilled facts.

## Demo

> Start a session, tell it you're a backend engineer who loves Python.  
> Close the tab. Open a new session.  
> Ask: "What stack should I use for my next side project?"  
> It already knows.

## Architecture

```
User message
    ↓
Memory retrieval  ←──── ChromaDB (semantic facts)
    +             ←──── SQLite   (recent turns)
Context injection
    ↓
LLM call (gpt-4o)
    ↓
Response → UI
    ↓ (every 4 turns)
Consolidation → extract new facts → ChromaDB
```

## Stack

- **LLM**: OpenAI GPT-4o
- **Embeddings**: text-embedding-3-small
- **Semantic memory**: ChromaDB (local persistent)
- **Episodic memory**: SQLite
- **API**: FastAPI
- **Frontend**: Vanilla HTML/JS (no framework)

## Setup

```bash
git clone <your-repo>
cd memory-agent

python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate

pip install -e .

cp .env.example .env
# edit .env and add your OPENAI_API_KEY
```

## Run

```bash
cd memory-agent
uvicorn api.server:app --reload --port 8000
```

Open http://localhost:8000

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| POST | `/chat` | Send a message |
| GET | `/memories/{user_id}` | List all semantic facts |
| DELETE | `/memories/{user_id}/{fact_id}` | Delete a fact |
| GET | `/sessions/{user_id}` | List past sessions |
| GET | `/history/{session_id}` | Get turn history |

## Memory inspector

The right-hand panel in the UI shows:
- **Retrieved this turn** — which facts were fetched from semantic memory and their similarity scores
- **Newly learned** — facts extracted by the consolidator after every 6 turns
- **All memories** — full semantic memory store

## What makes it stand out

- **Deduplication**: facts are content-addressed with UUID5 — same fact extracted twice stays once
- **Importance scoring**: consolidator rates each fact 1–5; low-importance facts are filtered out
- **Cross-session continuity**: semantic memory is keyed by `user_id`, not session — survives restarts
- **Live memory inspector**: makes the invisible visible — great for demos and interviews
