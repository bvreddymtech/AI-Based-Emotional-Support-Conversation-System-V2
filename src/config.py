"""Central configuration: paths, strategy labels, hyper-parameters."""
from dotenv import load_dotenv
load_dotenv()
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT / "data" / "raw"
DATA_PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
MODELS = ROOT / "models"

ESCONV_URL = ("https://raw.githubusercontent.com/thu-coai/"
              "Emotional-Support-Conversation/main/ESConv.json")
ESCONV_PATH = DATA_RAW / "ESConv.json"

# The 8 support strategies annotated in ESConv (Liu et al., 2021)
STRATEGIES = [
    "Question",
    "Restatement or Paraphrasing",
    "Reflection of feelings",
    "Self-disclosure",
    "Affirmation and Reassurance",
    "Providing Suggestions",
    "Information",
    "Others",
]
STRAT2ID = {s: i for i, s in enumerate(STRATEGIES)}
ID2STRAT = {i: s for s, i in STRAT2ID.items()}

STRATEGY_GUIDE = {
    "Question": "Ask an open, gentle question to understand the situation or feelings better.",
    "Restatement or Paraphrasing": "Restate the user's words in your own words to show you understood.",
    "Reflection of feelings": "Name and acknowledge the emotion the user seems to be feeling.",
    "Self-disclosure": "Normalise their feelings in general terms (for example, many people feel this way). You are an AI, so never claim personal memories, a past, or experiences of your own, and never mention self-harm.",
    "Affirmation and Reassurance": "Affirm their strengths, efforts and reassure them that their feelings are valid.",
    "Providing Suggestions": "Offer one or two gentle, practical, non-clinical suggestions they could consider.",
    "Information": "Give helpful, accurate, general information relevant to their situation.",
    "Others": "Use a natural conversational response (greeting, thanks, closing, encouragement).",
}

# Experiment variants
VARIANTS = {
    "A_baseline": dict(emotion=False, strategy=None),
    "B_emotion": dict(emotion=True, strategy=None),
    "C_strategy": dict(emotion=False, strategy="predicted"),
    "D_emotion_strategy": dict(emotion=True, strategy="predicted"),
    "E_oracle_strategy": dict(emotion=True, strategy="oracle"),
}

EMOTION_MODEL = "j-hartmann/emotion-english-distilroberta-base"
STRATEGY_BASE_MODEL = "roberta-base"
MAX_CONTEXT_TURNS = 6
MAX_LEN = 256
SEED = 42
