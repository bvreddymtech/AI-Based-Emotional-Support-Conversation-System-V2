"""Terminal chat:  python scripts/chat_cli.py --llm openai:gpt-4o-mini --planner heuristic"""
import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import MODELS
from src.emotion import EmotionAnalyzer
from src.llm import get_llm
from src.pipeline import ChatSession, SupportPipeline
from src.safety import DISCLAIMER
from src.strategy import HeuristicSelector, LLMPlanner, StrategyClassifier

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", default="mock")
    ap.add_argument("--planner", default="heuristic", choices=["classifier", "heuristic", "llm"])
    ap.add_argument("--clf-dir", default=str(MODELS / "strategy_clf"))
    ap.add_argument("--no-emotion-model", action="store_true")
    a = ap.parse_args()
    llm = get_llm(a.llm)
    emo = EmotionAnalyzer("lexicon" if a.no_emotion_model else "hf")
    sel = {"classifier": lambda: StrategyClassifier.load(a.clf_dir), "heuristic": HeuristicSelector,
           "llm": lambda: LLMPlanner(llm)}[a.planner]()
    s = ChatSession(SupportPipeline(llm, emo, sel))
    print(DISCLAIMER, "\nType 'quit' to exit.\n")
    while (u := input("You: ").strip()).lower() not in {"quit", "exit"}:
        o = s.send(u)
        print(f"  [{o['emotion']} | {o['strategy']}]\nBot: {o['response']}\n")
