from memory.episodic import get_recent_turns
from memory.semantic import retrieve_relevant


def build_context(user_id: str, session_id: str, current_message: str) -> tuple[str, list[dict]]:
    """
    Returns (system_prompt, retrieved_memories)
    The second value is exposed to the UI memory inspector.
    """
    memories = retrieve_relevant(user_id, current_message, top_k=5)
    recent = get_recent_turns(session_id, n=8)

    memory_block = ""
    if memories:
        lines = "\n".join(f"- {m['fact']} (relevance: {m['score']})" for m in memories)
        memory_block = f"\n## What I know about you\n{lines}\n"

    history_block = ""
    if recent:
        lines = "\n".join(f"{t['role'].capitalize()}: {t['content']}" for t in recent)
        history_block = f"\n## Recent conversation\n{lines}\n"

    system_prompt = f"""You are a helpful personal AI assistant with long-term memory.
{memory_block}{history_block}
Instructions:
- Use the above context naturally in your responses
- Never say "based on my records" or "according to my memory" — just use the knowledge
- If you learn something new and important about the user, acknowledge it naturally
- Be concise and helpful"""

    return system_prompt, memories
