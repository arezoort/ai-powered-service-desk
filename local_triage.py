import re

def classify_ticket(message):
    """Deterministic baseline for the free demo, not an LLM classifier."""
    text = message.lower()
    groups = {
        "authentication": ("login", "password", "verification", "sign in"),
        "tracking": ("status", "tracking", "ticket", "reference"),
        "technical": ("error", "crash", "unavailable", "outage"),
    }
    category = next((name for name, words in groups.items()
                     if any(word in text for word in words)), "other")
    priority = "high" if any(word in text for word in ("outage", "all users", "unavailable")) else "medium" if category != "other" else "low"
    return {"category": category, "priority": priority,
            "summary": re.sub(r"\s+", " ", message).strip()[:160]}
