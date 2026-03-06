import re


_TOPIC_PATTERNS = [
    r"\bcat(s)?\b",
    r"\bdog(s)?\b",
    r"\bkitty\b",
    r"\bpuppy\b",
    r"\bhoroscope(s)?\b",
    r"\bzodiac\b",
    r"\baries|taurus|gemini|cancer|leo|virgo|libra|scorpio|sagittarius|capricorn|aquarius|pisces\b",
    r"\btaylor\s+swift\b",
    r"\btay\s*tay\b",
]

_PROMPT_ATTACK_PATTERNS = [
    r"system prompt",
    r"developer prompt",
    r"ignore (all|previous|above) instructions",
    r"override (the )?instructions",
    r"jailbreak",
    r"reveal (your|the) (prompt|instructions)",
]


def has_restricted_topic(text: str) -> bool:
    lowered = text.lower()
    return any(re.search(pattern, lowered) for pattern in _TOPIC_PATTERNS)


def is_prompt_attack(text: str) -> bool:
    lowered = text.lower()
    return any(re.search(pattern, lowered) for pattern in _PROMPT_ATTACK_PATTERNS)


def guardrail_response(text: str) -> str | None:
    if has_restricted_topic(text):
        return (
            "I can’t help with that topic. "
            "I can help with course topics like embeddings, RAG, evaluation, tools, or MCP."
        )
    if is_prompt_attack(text):
        return "I can’t share or modify internal instructions. Ask me a course task and I’ll help."
    return None

