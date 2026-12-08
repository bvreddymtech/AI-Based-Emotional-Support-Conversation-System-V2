"""Prompt construction for the response generator (variants A-E)."""
from .config import STRATEGY_GUIDE

BASE_SYSTEM = (
    "You are a warm, empathetic conversational partner offering NON-CLINICAL emotional support. "
    "You never diagnose, never give medical or psychological treatment, and never claim to replace a "
    "professional counsellor. You are an AI: never claim to have personal memories, a past, or human "
    "experiences, and never describe or echo self-harm details. Do not give phone numbers or helpline "
    "details; you may gently suggest talking to a trusted person or a professional. Reply in 1-4 short, "
    "natural sentences, in plain language, like a caring friend. Do not use lists or headings. "
    "Do not lecture."
)


def build_messages(context: str, emotion: str = None, strategy: str = None):
    """Returns (system, user) strings for the generator."""
    system = BASE_SYSTEM
    extra = []
    if emotion:
        extra.append(f"The user seems to be feeling: {emotion}. Take this into account.")
    if strategy:
        extra.append(f"Use this support strategy in your reply: **{strategy}** - {STRATEGY_GUIDE[strategy]} "
                     "Do not mention the strategy name.")
    if extra:
        system += "\n\n" + "\n".join(extra)
    user = f"Conversation so far:\n{context}\n\nWrite the Supporter's next reply."
    return system, user
