"""Emotion / context analyser. Uses a Hugging Face emotion classifier when available,
otherwise a small lexicon fallback (so the pipeline runs offline for testing)."""
from typing import Dict

from .config import EMOTION_MODEL

LEXICON = {
    "sadness": ["sad", "cry", "lonely", "lost", "grief", "miss", "depressed", "hopeless", "down"],
    "fear": ["scared", "afraid", "anxious", "anxiety", "worried", "nervous", "panic", "fear"],
    "anger": ["angry", "furious", "hate", "mad", "annoyed", "unfair", "betrayed"],
    "disgust": ["disgust", "gross", "sick of"],
    "joy": ["happy", "glad", "excited", "great", "proud"],
    "surprise": ["shock", "surprised", "suddenly", "unexpected"],
}


class EmotionAnalyzer:
    def __init__(self, backend: str = "hf", model_name: str = EMOTION_MODEL, device: int = -1):
        self.backend = backend
        self.pipe = None
        if backend == "hf":
            from transformers import pipeline
            self.pipe = pipeline("text-classification", model=model_name, top_k=None, device=device,
                                 truncation=True, max_length=256)

    def analyze(self, text: str) -> Dict:
        if self.pipe is not None:
            scores = self.pipe(text)[0]
            best = max(scores, key=lambda s: s["score"])
            return {"emotion": best["label"], "confidence": float(best["score"]),
                    "scores": {s["label"]: float(s["score"]) for s in scores}}
        low = text.lower()
        counts = {e: sum(w in low for w in ws) for e, ws in LEXICON.items()}
        best = max(counts, key=counts.get)
        if counts[best] == 0:
            return {"emotion": "neutral", "confidence": 0.5, "scores": {}}
        return {"emotion": best, "confidence": min(1.0, 0.4 + 0.2 * counts[best]), "scores": counts}
