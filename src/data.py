"""ESConv loading, parsing into (context, emotion, situation, strategy, response) samples,
and conversation-level train/val/test splitting (no leakage)."""
import json
import random
from typing import Dict, List

import pandas as pd

from .config import ESCONV_PATH, ESCONV_URL, MAX_CONTEXT_TURNS, SEED, STRATEGIES


def download_esconv(path=ESCONV_PATH, url=ESCONV_URL) -> None:
    import requests
    path.parent.mkdir(parents=True, exist_ok=True)
    r = requests.get(url, timeout=120)
    r.raise_for_status()
    path.write_bytes(r.content)


def load_esconv(path=ESCONV_PATH) -> List[dict]:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run: python scripts/download_data.py")
    return json.loads(path.read_text(encoding="utf-8"))


def _to_int(x, default=None):
    try:
        return int(x)
    except (TypeError, ValueError):
        return default


def is_unsuccessful(conv: dict) -> bool:
    """A conversation counts as 'unsuccessful' if the seeker's emotion intensity did not
    drop (final >= initial) or empathy/relevance rating is low (<=2)."""
    s = (conv.get("survey_score") or {}).get("seeker", {})
    ini, fin = _to_int(s.get("initial_emotion_intensity")), _to_int(s.get("final_emotion_intensity"))
    low = any((_to_int(s.get(k), 5) or 5) <= 2 for k in ("empathy", "relevance"))
    no_drop = ini is not None and fin is not None and fin >= ini
    return bool(low or no_drop)


def format_context(turns: List[Dict[str, str]]) -> str:
    return "\n".join(f"{'User' if t['speaker'] == 'seeker' else 'Supporter'}: {t['text']}" for t in turns)


def conversation_to_samples(conv: dict, conv_id: int, max_turns: int = MAX_CONTEXT_TURNS) -> List[dict]:
    """One sample per supporter utterance that has a strategy annotation."""
    samples, history, strat_hist = [], [], []
    for turn in conv["dialog"]:
        text = turn["content"].strip()
        spk = turn["speaker"]
        if spk == "supporter":
            strat = (turn.get("annotation") or {}).get("strategy")
            if strat in STRATEGIES and history and history[-1]["speaker"] == "seeker":
                samples.append(dict(
                    conv_id=conv_id,
                    turn_idx=len(history),
                    emotion=conv.get("emotion_type", ""),
                    problem=conv.get("problem_type", ""),
                    situation=conv.get("situation", ""),
                    context=format_context(history[-max_turns:]),
                    last_user=history[-1]["text"],
                    prev_strategies=" > ".join(strat_hist[-3:]),
                    strategy=strat,
                    response=text,
                    unsuccessful=is_unsuccessful(conv),
                ))
            if strat:
                strat_hist.append(strat)
        history.append({"speaker": spk, "text": text})
    return samples


def build_dataframe(convs: List[dict]) -> pd.DataFrame:
    rows = []
    for i, c in enumerate(convs):
        rows.extend(conversation_to_samples(c, i))
    return pd.DataFrame(rows)


def split_by_conversation(df: pd.DataFrame, val=0.1, test=0.1, seed=SEED):
    ids = sorted(df.conv_id.unique())
    random.Random(seed).shuffle(ids)
    n_val, n_test = int(len(ids) * val), int(len(ids) * test)
    test_ids, val_ids = set(ids[:n_test]), set(ids[n_test:n_test + n_val])
    split = df.conv_id.map(lambda i: "test" if i in test_ids else "val" if i in val_ids else "train")
    return {k: df[split == k].reset_index(drop=True) for k in ("train", "val", "test")}


OFFICIAL_SEED = 13


def official_split_ids(n_convs: int, seed: int = OFFICIAL_SEED):
    """Reproduce the ESConv authors' split: shuffle with seed 13, 15% valid, 15% test, rest train."""
    order = list(range(n_convs))
    random.Random(seed).shuffle(order)
    n_dev = int(0.15 * n_convs)
    n_test = int(0.15 * n_convs)
    return {"val": set(order[:n_dev]),
            "test": set(order[n_dev:n_dev + n_test]),
            "train": set(order[n_dev + n_test:])}


def split_official(df: pd.DataFrame, n_convs: int):
    ids = official_split_ids(n_convs)
    which = df.conv_id.map(lambda i: "val" if i in ids["val"] else "test" if i in ids["test"] else "train")
    return {k: df[which == k].reset_index(drop=True) for k in ("train", "val", "test")}
