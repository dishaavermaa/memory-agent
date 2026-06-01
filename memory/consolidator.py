import json
import os
from openai import OpenAI
from memory.semantic import save_fact

client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

EXTRACTION_PROMPT = """You are a memory extraction system for a personal AI assistant.

Given a conversation excerpt, extract durable facts about the user that would still be useful weeks or months from now.

Rules:
- Extract only facts about the USER (not the assistant)
- Prefer preferences, goals, skills, habits, constraints over one-off opinions
- Skip small talk, greetings, and throwaway comments
- Merge similar facts — don't repeat
- Rate each fact 1-5 for long-term importance (5 = very important)
- Return valid JSON only, no markdown

Output format:
{"facts": [{"text": "...", "importance": 4}, ...]}
"""


def consolidate(user_id: str, turns: list[dict]) -> list[str]:
    if not turns:
        return []

    conversation = "\n".join(
        f"{t['role'].upper()}: {t['content']}" for t in turns
    )

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        temperature=0.1,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": EXTRACTION_PROMPT},
            {"role": "user", "content": f"Extract facts from:\n\n{conversation}"}
        ]
    )

    raw = response.choices[0].message.content
    data = json.loads(raw)
    facts = data.get("facts", [])

    saved = []
    for item in facts:
        text = item.get("text", "")
        importance = item.get("importance", 3)
        if text and importance >= 2:
            save_fact(user_id, text, metadata={"importance": str(importance)})
            saved.append(text)

    return saved
