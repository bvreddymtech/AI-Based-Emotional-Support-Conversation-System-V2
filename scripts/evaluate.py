"""Evaluate generated responses for all variants and produce tables + plots.
Example:
  python scripts/evaluate.py --judge openai:gpt-4o-mini --bertscore
  python scripts/evaluate.py --judge mock        # offline smoke test
"""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm

from src import metrics as M
from src.config import RESULTS, STRATEGIES, VARIANTS
from src.llm import get_llm
from src.safety import violates_scope

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen-dir", default=str(RESULTS / "generations"))
    ap.add_argument("--judge", default="mock", help="LLM spec for judge + strategy labeller (use a strong model)")
    ap.add_argument("--bertscore", action="store_true")
    ap.add_argument("--meteor", action="store_true", help="also compute METEOR (downloads NLTK wordnet)")
    ap.add_argument("--max-n", type=int, default=0, help="judge only the first N rows per variant (0 = all); saves tokens")
    ap.add_argument("--out", default=str(RESULTS))
    a = ap.parse_args()

    gen_dir, out = Path(a.gen_dir), Path(a.out)
    judge_llm = get_llm(a.judge)
    rows, per_sample, dists = [], {}, {}
    gold_dist = None

    for v in VARIANTS:
        p = gen_dir / f"{v}.jsonl"
        if not p.exists():
            continue
        df = pd.read_json(p, lines=True)
        if a.max_n:
            df = df.head(a.max_n)
        hyps, refs = df.response.tolist(), df.gold_response.tolist()
        if gold_dist is None:
            gold_dist = M.strategy_distribution(df.gold_strategy.tolist())

        # resumable judging: every judged row is cached on disk, so a rate limit or Ctrl+C loses nothing
        out.mkdir(exist_ok=True)
        cache_p = out / f"judge_cache_{v}.jsonl"
        cache = {}
        if cache_p.exists():
            for line in open(cache_p, encoding="utf-8"):
                d = json.loads(line)
                if not any(x != x for x in d["scores"].values()):   # drop NaN rows so they are retried
                    cache[d["i"]] = d
        with open(cache_p, "a", encoding="utf-8") as cf:
            for i, r in tqdm(list(enumerate(df.itertuples())), desc=f"judge {v}"):
                if i in cache:
                    continue
                d = {"i": i,
                     "label": M.label_strategy(judge_llm, r.response, r.context),
                     "scores": M.judge(judge_llm, r.context, r.response, r.pred_strategy)}
                cache[i] = d
                cf.write(json.dumps(d) + "\n"); cf.flush()
        labels = [cache[i]["label"] for i in range(len(df))]
        scores = [cache[i]["scores"] for i in range(len(df))]
        sc = pd.DataFrame(scores)
        per_sample[v] = sc
        dist = M.strategy_distribution(labels)
        dists[v] = dist

        row = {"variant": v, "n": len(df)}
        row.update({k: round(x, 2) for k, x in M.bleu_scores(hyps, refs).items()})
        row["rougeL"] = round(M.rouge_l(hyps, refs), 2)
        if a.bertscore:
            row["bertscore_f1"] = round(M.bert_score(hyps, refs), 2)
        if a.meteor:
            row["meteor"] = round(M.meteor(hyps, refs), 2)
        row["distinct1"] = round(M.distinct_n(hyps, 1), 3)
        row["distinct2"] = round(M.distinct_n(hyps, 2), 3)
        row["avg_len"] = round(M.avg_length(hyps), 1)
        if df.pred_strategy.notna().any():
            m = df.dropna(subset=["pred_strategy"])
            row.update({k: round(x, 2) for k, x in M.strategy_selection_metrics(m.gold_strategy.tolist(), m.pred_strategy.tolist()).items()})
            row["follow_rate"] = round(float(np.mean([l == p_ for l, p_ in zip(np.array(labels)[m.index], m.pred_strategy)])) * 100, 2)
        row["gen_strategy_entropy"] = round(M.entropy(dist), 3)
        row["gen_top_strategy_share"] = round(max(dist.values()) * 100, 1)
        row["kl_vs_gold"] = round(M.kl_divergence(dist, gold_dist), 3)
        for k in M.JUDGE_DIMS:
            row[f"judge_{k}"] = round(float(sc[k].mean()), 3)
        row["judge_avg"] = round(float(sc.mean(axis=1).mean()), 3)
        row["scope_violations"] = int(sum(violates_scope(h) for h in hyps))
        rows.append(row)

    if not rows:
        sys.exit(f"No generations found in {gen_dir}. Run scripts/run_experiments.py first.")

    print("Judge tokens used this run:", getattr(judge_llm, "tokens_used", "n/a"))
    summary = pd.DataFrame(rows).set_index("variant")
    out.mkdir(exist_ok=True)
    summary.to_csv(out / "summary.csv")
    (out / "summary.md").write_text(summary.to_markdown() if hasattr(summary, "to_markdown") else summary.to_string())
    print("\n", summary.T.to_string())

    # significance vs baseline
    if "A_baseline" in per_sample:
        sig = {}
        base = per_sample["A_baseline"].mean(axis=1)
        for v, sc in per_sample.items():
            if v != "A_baseline":
                sig[v] = round(M.paired_wilcoxon(sc.mean(axis=1).tolist(), base.tolist()), 4)
        (out / "significance_vs_baseline.json").write_text(json.dumps(sig, indent=2))
        print("\nWilcoxon p-values (judge avg vs baseline):", sig)

    # plots
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.5))
    summary[[f"judge_{k}" for k in M.JUDGE_DIMS]].plot.bar(ax=ax[0], title="LLM-judge scores (1-5)")
    ax[0].legend(fontsize=7); ax[0].set_ylim(1, 5)
    summary["gen_strategy_entropy"].plot.bar(ax=ax[1], title="Strategy entropy of generations (max 3.0)")
    pd.DataFrame(dists).reindex(STRATEGIES).plot.barh(ax=ax[2], title="Generated strategy distribution")
    ax[2].legend(fontsize=6)
    plt.tight_layout()
    plt.savefig(out / "comparison.png", dpi=150)
    print(f"\nSaved {out/'summary.csv'}, summary.md, comparison.png")
