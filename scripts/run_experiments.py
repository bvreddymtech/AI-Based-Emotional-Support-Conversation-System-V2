"""Generate responses for each variant (A-E) on the test set. Resumable.
Example:
  python scripts/run_experiments.py --llm openai:gpt-4o-mini --planner classifier --n 200
  python scripts/run_experiments.py --llm mock --planner heuristic --n 30 --no-emotion-model   # offline smoke test
"""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pandas as pd
from tqdm import tqdm

from src.config import DATA_PROC, MODELS, RESULTS, VARIANTS
from src.emotion import EmotionAnalyzer
from src.llm import get_llm
from src.pipeline import SupportPipeline
from src.strategy import HeuristicSelector, LLMPlanner, StrategyClassifier

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", default="mock")
    ap.add_argument("--planner", default="heuristic", choices=["classifier", "heuristic", "llm"])
    ap.add_argument("--clf-dir", default=str(MODELS / "strategy_clf"))
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS))
    ap.add_argument("--n", type=int, default=100, help="number of test samples (0 = all)")
    ap.add_argument("--split", default="test")
    ap.add_argument("--no-emotion-model", action="store_true", help="use lexicon instead of HF emotion model")
    ap.add_argument("--gold-emotion", action="store_true", help="feed ESConv gold emotion label instead of predicted")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()

    df = pd.read_json(DATA_PROC / f"{a.split}.jsonl", lines=True)
    if a.n:
        df = df.sample(n=min(a.n, len(df)), random_state=42).reset_index(drop=True)

    llm = get_llm(a.llm)
    emo = EmotionAnalyzer("lexicon" if a.no_emotion_model else "hf")
    sel = {"classifier": lambda: StrategyClassifier.load(a.clf_dir), "heuristic": HeuristicSelector,
           "llm": lambda: LLMPlanner(llm)}[a.planner]()
    pipe = SupportPipeline(llm, emo, sel, temperature=a.temperature)

    out_dir = RESULTS / (f"gen_{a.tag}" if a.tag else "generations")
    out_dir.mkdir(parents=True, exist_ok=True)
    for v in a.variants:
        path = out_dir / f"{v}.jsonl"
        done = sum(1 for _ in open(path, encoding="utf-8")) if path.exists() else 0
        with open(path, "a", encoding="utf-8") as f:
            for r in tqdm(list(df.itertuples())[done:], desc=v, initial=done, total=len(df)):
                out = pipe.run(r.context, r.last_user, v, prev_strategies=r.prev_strategies,
                               oracle_strategy=r.strategy, gold_emotion=r.emotion if a.gold_emotion else None,
                               safety=False)
                f.write(json.dumps(dict(
                    conv_id=int(r.conv_id), turn_idx=int(r.turn_idx), context=r.context,
                    gold_strategy=r.strategy, gold_response=r.response, gold_emotion=r.emotion,
                    pred_strategy=out["strategy"], pred_emotion=out["emotion"], response=out["response"],
                    variant=v), ensure_ascii=False) + "\n")
                f.flush()
    print(f"Saved generations to {out_dir}")
    print("Tokens used this run:", getattr(llm, "tokens_used", "n/a"))