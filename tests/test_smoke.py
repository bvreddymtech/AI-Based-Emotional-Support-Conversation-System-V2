"""Offline smoke tests (no GPU / API / downloads needed except ESConv.json for data tests)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pytest

from src.config import ESCONV_PATH, STRATEGIES
from src.emotion import EmotionAnalyzer
from src.llm import MockLLM
from src.metrics import distinct_n, entropy, judge, label_strategy, strategy_distribution
from src.pipeline import ChatSession, SupportPipeline
from src.safety import is_crisis, violates_scope
from src.strategy import HeuristicSelector, match_strategy


def make_pipe():
    return SupportPipeline(MockLLM(), EmotionAnalyzer("lexicon"), HeuristicSelector())


def test_safety_detects_crisis():
    assert is_crisis("I want to kill myself")
    assert not is_crisis("I failed my exam and feel sad")
    assert violates_scope("You have depression, take 50 mg daily")


def test_pipeline_variants_and_crisis():
    p = make_pipe()
    for v in ["A_baseline", "B_emotion", "C_strategy", "D_emotion_strategy", "E_oracle_strategy"]:
        o = p.run("User: I'm scared about exams", "I'm scared about exams", v, oracle_strategy="Question")
        assert o["response"] and not o["crisis"]
    assert p.run("User: x", "I want to die", "D_emotion_strategy")["crisis"]


def test_chat_session_tracks_strategies():
    s = ChatSession(make_pipe())
    s.send("I'm so anxious about my job")
    s.send("It keeps getting worse")
    assert len(s.strategies) == 2 and len(s.turns) == 4


def test_metrics():
    d = strategy_distribution(["Question"] * 8)
    assert entropy(d) == 0
    assert 0 < distinct_n(["a b c a b c"], 2) <= 1
    assert match_strategy("Reflection of feelings") == "Reflection of feelings"
    llm = MockLLM()
    assert label_strategy(llm, "Could you tell me more?", "User: hi") in STRATEGIES
    assert set(judge(llm, "User: hi", "hello", None)) >= {"relevance", "empathy"}


@pytest.mark.skipif(not ESCONV_PATH.exists(), reason="run scripts/download_data.py first")
def test_data_split_no_leakage():
    from src.data import build_dataframe, load_esconv, split_by_conversation
    df = build_dataframe(load_esconv())
    sp = split_by_conversation(df)
    ids = {k: set(v.conv_id) for k, v in sp.items()}
    assert not (ids["train"] & ids["test"]) and not (ids["train"] & ids["val"]) and not (ids["val"] & ids["test"])
    assert set(df.strategy) <= set(STRATEGIES)
