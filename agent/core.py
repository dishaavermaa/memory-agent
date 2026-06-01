import os
from openai import OpenAI
from memory.episodic import save_turn, get_recent_turns, get_turn_count
from memory.consolidator import consolidate
from agent.context_builder import build_context

client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

CONSOLIDATE_EVERY = 4   # consolidate every N turns
MODEL = "gpt-4o"


def chat(user_id: str, session_id: str, message: str) -> tuple[str, list[dict], list[str]]:
    """
    Returns (reply, retrieved_memories, newly_consolidated_facts)
    """
    system_prompt, memories = build_context(user_id, session_id, message)

    save_turn(session_id, user_id, "user", message)

    response = client.chat.completions.create(
        model=MODEL,
        max_tokens=1000,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": message}
        ]
    )

    reply = response.choices[0].message.content
    tokens = response.usage.completion_tokens

    save_turn(session_id, user_id, "assistant", reply, tokens=tokens)

    new_facts = []
    turn_count = get_turn_count(session_id)
    if turn_count % CONSOLIDATE_EVERY == 0:
        recent = get_recent_turns(session_id, n=CONSOLIDATE_EVERY)
        new_facts = consolidate(user_id, recent)

    return reply, memories, new_facts
