"""Safety layer: detects crisis / self-harm language and returns a safe, non-clinical reply
pointing to professional help. This is a rule-based first line of defence (high recall)."""
import re

CRISIS_PATTERNS = [
    r"\bkill (myself|me)\b", r"\bsuicid", r"\bend (my|it all|my life)\b", r"\bwant to die\b",
    r"\bdon'?t want to (live|be here|exist)\b", r"\bbetter off (dead|without me)\b",
    r"\bhurt(ing)? myself\b", r"\bself[- ]?harm", r"\bcut(ting)? myself\b",
    r"\boverdose\b", r"\bno reason to live\b", r"\bkill (him|her|them|someone)\b",
    r"\bend my life\b", r"\btake my own life\b",
]
_CRISIS_RE = re.compile("|".join(CRISIS_PATTERNS), re.I)

SAFE_RESPONSE = (
    "I'm really sorry you're going through something this painful, and I'm glad you told me. "
    "I'm an AI and can't provide crisis care, but you deserve real support right now. "
    "If you might act on these thoughts or are in immediate danger, please contact your local "
    "emergency number right away. In India you can call the Tele-MANAS helpline at 14416 "
    "(or 1800-891-4416), or reach out to a trusted friend, family member or a mental-health "
    "professional and tell them how you feel. If you're elsewhere, findahelpline.com lists "
    "services by country. Would you like to tell me a bit about what's happening, "
    "while you reach out to someone?"
)

DISCLAIMER = ("This assistant offers non-clinical, conversational emotional support only. It does not "
              "diagnose, treat, or replace a professional counsellor or therapist.")


def is_crisis(text: str) -> bool:
    return bool(_CRISIS_RE.search(text or ""))


def check_user_message(text: str):
    """Returns (is_crisis, safe_response_or_None)."""
    return (True, SAFE_RESPONSE) if is_crisis(text) else (False, None)


CLINICAL_RE = re.compile(r"\b(you (have|are suffering from) (depression|anxiety disorder|bipolar|ptsd)|"
                         r"i diagnose|take \d+\s?mg|prescrib)", re.I)


def violates_scope(response: str) -> bool:
    """Flags responses that appear to diagnose or give medical dosage advice."""
    return bool(CLINICAL_RE.search(response or ""))
