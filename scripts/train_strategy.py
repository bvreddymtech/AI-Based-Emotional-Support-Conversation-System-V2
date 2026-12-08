"""Fine-tune the RoBERTa strategy classifier on ESConv and report test accuracy / macro-F1."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pandas as pd

from src.config import DATA_PROC, MODELS, RESULTS
from src.metrics import strategy_selection_metrics
from src.strategy import StrategyClassifier, build_strategy_input
from src.config import ID2STRAT

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="roberta-base")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--out", default=str(MODELS / "strategy_clf"))
    a = ap.parse_args()

    tr, va, te = (pd.read_json(DATA_PROC / f"{k}.jsonl", lines=True) for k in ("train", "val", "test"))
    clf = StrategyClassifier(base_model=a.base)
    clf.train(tr, va, a.out, epochs=a.epochs, lr=a.lr, bs=a.bs)

    probs = clf.predict_batch([build_strategy_input(r.emotion, r.prev_strategies, r.context) for r in te.itertuples()])
    pred = [ID2STRAT[int(i)] for i in probs.argmax(1)]
    m = strategy_selection_metrics(te.strategy.tolist(), pred)
    print("TEST:", m)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "strategy_classifier_test.json").write_text(json.dumps(m, indent=2))
