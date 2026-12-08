"""Parse ESConv -> samples, official ESConv split (seed 13, 70/15/15), save JSONL, print + plot statistics."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import DATA_PROC, RESULTS, STRATEGIES
from src.data import build_dataframe, load_esconv, official_split_ids, split_official

if __name__ == "__main__":
    convs = load_esconv()
    df = build_dataframe(convs)
    splits = split_official(df, len(convs))
    ids = official_split_ids(len(convs))
    print("Official ESConv split (seed 13): train %d / val %d / test %d conversations" % (len(ids["train"]), len(ids["val"]), len(ids["test"])))
    DATA_PROC.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    for k, v in splits.items():
        v.to_json(DATA_PROC / f"{k}.jsonl", orient="records", lines=True, force_ascii=False)
        print(f"{k:5s}: {len(v):6d} samples from {v.conv_id.nunique():4d} conversations")

    print(f"\nTotal conversations: {len(convs)} | samples: {len(df)}")
    print(f"Unsuccessful conversations: {df[df.unsuccessful].conv_id.nunique()}")
    print("\nStrategy distribution (%):")
    print((df.strategy.value_counts(normalize=True) * 100).round(1).to_string())
    print("\nEmotion types:", df.drop_duplicates('conv_id').emotion.value_counts().to_dict())
    print("Problem types:", df.drop_duplicates('conv_id').problem.value_counts().to_dict())

    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    df.strategy.value_counts().reindex(STRATEGIES).plot.barh(ax=ax[0], title="Strategy distribution")
    df.drop_duplicates("conv_id").emotion.value_counts().plot.bar(ax=ax[1], title="Emotion types")
    plt.tight_layout()
    plt.savefig(RESULTS / "data_stats.png", dpi=150)
    print("\nSaved plots to results/data_stats.png")
