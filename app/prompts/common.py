"""Helpers shared by prompt builders."""

from app.schemas.chat import ChatMessage


def format_history(history: list[ChatMessage], max_chars_per_message: int = 800) -> str:
    """Render conversation history as plain ``User:`` / ``Assistant:`` lines."""
    if not history:
        return "(no previous messages)"
    lines = []
    for message in history:
        speaker = "User" if message.role == "user" else "Assistant"
        content = message.content
        if len(content) > max_chars_per_message:
            content = content[:max_chars_per_message] + " ..."
        lines.append(f"{speaker}: {content}")
    return "\n".join(lines)
