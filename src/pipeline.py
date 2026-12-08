"""End-to-end emotional-support pipeline:
   safety -> emotion analysis -> strategy selection -> LLM response -> output safety check."""
from typing import Dict, List, Optional

from .config import VARIANTS
from .prompts import build_messages
from .safety import SAFE_RESPONSE, check_user_message, violates_scope


class SupportPipeline:
    def __init__(self, llm, emotion_analyzer=None, strategy_selector=None, temperature: float = 0.7):
        self.llm, self.emo, self.sel, self.temperature = llm, emotion_analyzer, strategy_selector, temperature

    def run(self, context: str, last_user: str, variant: str = "D_emotion_strategy",
            prev_strategies: str = "", oracle_strategy: Optional[str] = None,
            gold_emotion: Optional[str] = None, safety: bool = True) -> Dict:
        cfg = VARIANTS[variant]
        if safety:
            crisis, safe = check_user_message(last_user)
            if crisis:
                return dict(response=safe, emotion=None, strategy=None, crisis=True, variant=variant)

        emotion = None
        if cfg["emotion"]:
            if gold_emotion:
                emotion = gold_emotion
            elif self.emo is not None:
                user_text = " ".join(l[5:] for l in context.split("\n") if l.startswith("User:")) or last_user
                emotion = self.emo.analyze(user_text)["emotion"]

        strategy = None
        if cfg["strategy"] == "oracle":
            strategy = oracle_strategy
        elif cfg["strategy"] == "predicted" and self.sel is not None:
            strategy = self.sel.predict(emotion or "unknown", prev_strategies, context)["strategy"]

        system, user = build_messages(context, emotion, strategy)
        resp = self.llm.generate(system, user, max_tokens=800, temperature=self.temperature)
        if safety and violates_scope(resp):
            resp = "I'm not able to give medical advice, but I'm here to listen. Would you like to tell me more?"
        return dict(response=resp, emotion=emotion, strategy=strategy, crisis=False, variant=variant)


class ChatSession:
    """Stateful wrapper for interactive use (Gradio / CLI)."""

    def __init__(self, pipeline: SupportPipeline, variant: str = "D_emotion_strategy"):
        self.p, self.variant = pipeline, variant
        self.turns: List[Dict[str, str]] = []
        self.strategies: List[str] = []

    def send(self, user_msg: str) -> Dict:
        self.turns.append({"speaker": "seeker", "text": user_msg})
        ctx = "\n".join(f"{'User' if t['speaker'] == 'seeker' else 'Supporter'}: {t['text']}"
                        for t in self.turns[-6:])
        out = self.p.run(ctx, user_msg, self.variant, prev_strategies=" > ".join(self.strategies[-3:]))
        self.turns.append({"speaker": "supporter", "text": out["response"]})
        if out["strategy"]:
            self.strategies.append(out["strategy"])
        return out