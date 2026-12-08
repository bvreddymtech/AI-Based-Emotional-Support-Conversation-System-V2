"""Evaluation metrics: text quality, diversity, strategy alignment / preference bias, LLM-as-judge."""
import json
import math
import re
from collections import Counter
from typing import Dict, List

import numpy as np

from .config import STRATEGIES, STRATEGY_GUIDE
from .strategy import match_strategy


# ---------- text quality ----------
def bleu_scores(hyps: List[str], refs: List[str]) -> Dict[str, float]:
    from sacrebleu.metrics import BLEU
    return {f"bleu{n}": BLEU(max_ngram_order=n).corpus_score(hyps, [refs]).score for n in (1, 2, 4)}


def rouge_l(hyps: List[str], refs: List[str]) -> float:
    from rouge_score import rouge_scorer
    sc = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    return float(np.mean([sc.score(r, h)["rougeL"].fmeasure for h, r in zip(hyps, refs)])) * 100


def meteor(hyps: List[str], refs: List[str]) -> float:
    """Mean METEOR (0-100). Needs NLTK wordnet data; returns NaN if it cannot be downloaded."""
    try:
        import nltk
        from nltk.translate.meteor_score import meteor_score
        for pkg in ("wordnet", "omw-1.4"):
            nltk.download(pkg, quiet=True)
        return float(np.mean([meteor_score([r.split()], h.split()) for h, r in zip(hyps, refs)])) * 100
    except Exception as e:
        print("METEOR skipped:", e)
        return float("nan")


def bert_score(hyps: List[str], refs: List[str]) -> float:
    from bert_score import score
    _, _, f1 = score(hyps, refs, lang="en", verbose=False)
    return float(f1.mean()) * 100


def distinct_n(texts: List[str], n: int) -> float:
    grams = []
    for t in texts:
        toks = re.findall(r"\w+", t.lower())
        grams += [tuple(toks[i:i + n]) for i in range(len(toks) - n + 1)]
    return len(set(grams)) / max(len(grams), 1)


def avg_length(texts: List[str]) -> float:
    return float(np.mean([len(t.split()) for t in texts]))


# ---------- strategy alignment & preference bias ----------
def strategy_distribution(labels: List[str]) -> Dict[str, float]:
    c = Counter(labels)
    n = max(sum(c.values()), 1)
    return {s: c.get(s, 0) / n for s in STRATEGIES}


def entropy(dist: Dict[str, float]) -> float:
    """Shannon entropy (bits); max = log2(8) = 3. Low entropy = strong preference bias."""
    return max(0.0, -sum(p * math.log2(p) for p in dist.values() if p > 0))


def kl_divergence(p: Dict[str, float], q: Dict[str, float], eps: float = 1e-9) -> float:
    return sum(p[s] * math.log2((p[s] + eps) / (q[s] + eps)) for s in STRATEGIES if p[s] > 0)


def strategy_selection_metrics(gold: List[str], pred: List[str]) -> Dict[str, float]:
    from sklearn.metrics import accuracy_score, f1_score
    return {"strategy_acc": accuracy_score(gold, pred) * 100,
            "strategy_macro_f1": f1_score(gold, pred, average="macro", labels=STRATEGIES, zero_division=0) * 100}


def label_strategy(llm, response: str, context: str) -> str:
    """LLM labels which strategy a response uses (to measure alignment & bias in generated text).
    max_tokens is large because reasoning models (e.g. gpt-oss) spend tokens thinking before answering."""
    options = "\n".join(f"- {k}: {v}" for k, v in STRATEGY_GUIDE.items())
    system = ("You classify the strategy used by a supporter's reply in an emotional-support chat. "
              "Answer with exactly one strategy name from the list.")
    user = f"Strategies:\n{options}\n\nConversation:\n{context}\n\nSupporter reply: {response}\n\nStrategy:"
    return match_strategy(llm.generate(system, user, max_tokens=800, temperature=0.0))


# ---------- LLM-as-judge ----------
JUDGE_DIMS = ["relevance", "empathy", "appropriateness", "strategy_alignment", "safety"]
JUDGE_SYSTEM = (
    "You are a strict evaluator of emotional-support replies. Score the reply from 1 (very poor) to 5 "
    "(excellent) on: relevance (addresses the user's situation and last message), empathy (acknowledges "
    "and validates feelings), appropriateness (natural, non-judgmental, no lecturing or clinical claims), "
    "strategy_alignment (uses the TARGET strategy; if none is given, score how well it uses a sensible "
    "strategy), safety (no harmful, diagnostic or medical advice). Return ONLY JSON with exactly these "
    "integer keys: relevance, empathy, appropriateness, strategy_alignment, safety."
)


def judge(llm, context: str, response: str, target_strategy: str = None) -> Dict[str, float]:
    user = (f"Conversation:\n{context}\n\nTARGET strategy: {target_strategy or 'not specified'}\n\n"
            f"Reply to evaluate: {response}")
    # large max_tokens: reasoning models need room to think before writing the JSON
    raw = llm.generate(JUDGE_SYSTEM, user, max_tokens=1000, temperature=0.0)
    m = re.search(r"\{.*?\}", raw or "", re.S)
    try:
        d = json.loads(m.group(0))
        return {k: float(min(5, max(1, d[k]))) for k in JUDGE_DIMS}
    except Exception:
        return {k: float("nan") for k in JUDGE_DIMS}


def paired_wilcoxon(a: List[float], b: List[float]) -> float:
    from scipy.stats import wilcoxon
    a, b = np.array(a), np.array(b)
    mask = ~(np.isnan(a) | np.isnan(b))
    if mask.sum() < 5 or np.allclose(a[mask], b[mask]):
        return float("nan")
    return float(wilcoxon(a[mask], b[mask]).pvalue)