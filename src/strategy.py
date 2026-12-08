"""Support-strategy selection.
 - StrategyClassifier : fine-tuned RoBERTa (trained on ESConv, conversation-level split)
 - HeuristicSelector  : tiny rule-based fallback (offline tests / sanity baseline)
 - LLMPlanner         : asks an LLM to plan the next strategy (zero-shot)
"""
import json
import re
from pathlib import Path
from typing import Dict, List

import numpy as np

from .config import ID2STRAT, MAX_LEN, STRAT2ID, STRATEGIES, STRATEGY_BASE_MODEL, STRATEGY_GUIDE


def build_strategy_input(emotion: str, prev_strategies: str, context: str) -> str:
    return f"emotion: {emotion} | previous strategies: {prev_strategies or 'none'} | {context}"


class HeuristicSelector:
    def predict(self, emotion: str, prev_strategies: str, context: str) -> Dict:
        prev = [s.strip() for s in prev_strategies.split(">")] if prev_strategies else []
        if not prev:
            s = "Question"
        elif prev[-1] == "Question":
            s = "Reflection of feelings"
        elif prev[-1] == "Reflection of feelings":
            s = "Affirmation and Reassurance"
        elif prev[-1] == "Affirmation and Reassurance":
            s = "Providing Suggestions"
        else:
            s = "Question"
        return {"strategy": s, "probs": {s: 1.0}}


class LLMPlanner:
    def __init__(self, llm):
        self.llm = llm

    def predict(self, emotion: str, prev_strategies: str, context: str) -> Dict:
        options = "\n".join(f"- {k}: {v}" for k, v in STRATEGY_GUIDE.items())
        system = ("You plan the next move of an emotional-support conversation. Choose the single best "
                  "support strategy for the supporter's NEXT reply. Avoid repeating the same strategy "
                  "over and over; adapt to the stage of the conversation. Answer with the strategy name only.")
        user = (f"Strategies:\n{options}\n\nUser emotion: {emotion}\n"
                f"Previous supporter strategies: {prev_strategies or 'none'}\n\nConversation:\n{context}\n\n"
                "Best next strategy:")
        out = self.llm.generate(system, user, max_tokens=800, temperature=0.0)
        return {"strategy": match_strategy(out), "probs": {}}


def match_strategy(text: str) -> str:
    t = (text or "").lower()
    for s in STRATEGIES:
        if s.lower() in t:
            return s
    for key, s in [("restat", "Restatement or Paraphrasing"), ("paraphras", "Restatement or Paraphrasing"),
                   ("reflect", "Reflection of feelings"), ("disclos", "Self-disclosure"),
                   ("affirm", "Affirmation and Reassurance"), ("reassur", "Affirmation and Reassurance"),
                   ("suggest", "Providing Suggestions"), ("inform", "Information"), ("question", "Question")]:
        if key in t:
            return s
    return "Others"


class StrategyClassifier:
    """Fine-tuned encoder classifier. Use .train(...) once, then StrategyClassifier.load(dir)."""

    def __init__(self, model_dir: str = None, base_model: str = STRATEGY_BASE_MODEL, device: str = None):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        src = model_dir or base_model
        self.tok = AutoTokenizer.from_pretrained(src, truncation_side="left")
        self.model = AutoModelForSequenceClassification.from_pretrained(
            src, num_labels=len(STRATEGIES), id2label=ID2STRAT, label2id=STRAT2ID).to(self.device)

    @classmethod
    def load(cls, model_dir):
        return cls(model_dir=str(model_dir))

    def predict_batch(self, texts: List[str], bs: int = 32) -> np.ndarray:
        torch = self.torch
        self.model.eval()
        out = []
        for i in range(0, len(texts), bs):
            enc = self.tok(texts[i:i + bs], truncation=True, max_length=MAX_LEN, padding=True,
                           return_tensors="pt").to(self.device)
            with torch.no_grad():
                out.append(torch.softmax(self.model(**enc).logits, -1).cpu().numpy())
        return np.concatenate(out)

    def predict(self, emotion: str, prev_strategies: str, context: str) -> Dict:
        probs = self.predict_batch([build_strategy_input(emotion, prev_strategies, context)])[0]
        return {"strategy": ID2STRAT[int(probs.argmax())],
                "probs": {ID2STRAT[i]: float(p) for i, p in enumerate(probs)}}

    def train(self, train_df, val_df, out_dir, epochs=4, lr=2e-5, bs=16, class_weights=True):
        import torch
        from sklearn.metrics import accuracy_score, f1_score
        from transformers import Trainer, TrainingArguments

        def enc(df):
            texts = [build_strategy_input(r.emotion, r.prev_strategies, r.context) for r in df.itertuples()]
            e = self.tok(texts, truncation=True, max_length=MAX_LEN)
            e["labels"] = [STRAT2ID[s] for s in df.strategy]
            return e

        class DS(torch.utils.data.Dataset):
            def __init__(s, e): s.e = e
            def __len__(s): return len(s.e["labels"])
            def __getitem__(s, i): return {k: v[i] for k, v in s.e.items()}

        counts = train_df.strategy.value_counts()
        w = torch.tensor([len(train_df) / (len(STRATEGIES) * max(counts.get(s, 1), 1)) for s in STRATEGIES],
                         dtype=torch.float).to(self.device) if class_weights else None

        class WTrainer(Trainer):
            def compute_loss(self, model, inputs, return_outputs=False, **kw):
                labels = inputs.pop("labels")
                out = model(**inputs)
                loss = torch.nn.functional.cross_entropy(out.logits, labels, weight=w)
                return (loss, out) if return_outputs else loss

        def metrics(p):
            pred = p.predictions.argmax(-1)
            return {"accuracy": accuracy_score(p.label_ids, pred),
                    "macro_f1": f1_score(p.label_ids, pred, average="macro")}

        args = TrainingArguments(output_dir=str(out_dir), num_train_epochs=epochs, learning_rate=lr,
                                 per_device_train_batch_size=bs, per_device_eval_batch_size=64,
                                 eval_strategy="epoch", save_strategy="epoch", load_best_model_at_end=True,
                                 metric_for_best_model="macro_f1", save_total_limit=1, report_to="none",
                                 fp16=torch.cuda.is_available(), logging_steps=50, seed=42)
        from transformers import DataCollatorWithPadding
        tr = WTrainer(model=self.model, args=args, train_dataset=DS(enc(train_df)), eval_dataset=DS(enc(val_df)),
                      data_collator=DataCollatorWithPadding(self.tok), compute_metrics=metrics)
        tr.train()
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(out_dir)
        self.tok.save_pretrained(out_dir)
        return tr.evaluate()
