"""OPTIONAL: LoRA fine-tune an open instruct LLM on ESConv so it follows the (emotion, strategy) conditioning.
Needs a GPU (Colab T4 works with a 1-3B model in 4-bit).
  python scripts/finetune_llm_lora.py --model Qwen/Qwen2.5-1.5B-Instruct --epochs 1 --max-train 3000
Then use:  --llm "hf:Qwen/Qwen2.5-1.5B-Instruct@models/lora_llm"
"""
import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pandas as pd
import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, DataCollatorForSeq2Seq,
                          Trainer, TrainingArguments)

from src.config import DATA_PROC, MODELS
from src.prompts import build_messages

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--max-train", type=int, default=3000)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--out", default=str(MODELS / "lora_llm"))
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.model)
    kw = {"device_map": "auto"}
    if torch.cuda.is_available():
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_compute_dtype=torch.float16)
    model = AutoModelForCausalLM.from_pretrained(a.model, **kw)
    if torch.cuda.is_available():
        model = prepare_model_for_kbit_training(model)
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
                                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))
    model.print_trainable_parameters()

    df = pd.read_json(DATA_PROC / "train.jsonl", lines=True)
    df = df[~df.unsuccessful]  # learn only from successful conversations
    df = df.sample(n=min(a.max_train, len(df)), random_state=42)

    feats = []
    for r in df.itertuples():
        # train with (emotion, gold strategy) conditioning = prompt variant E/D
        system, user = build_messages(r.context, r.emotion, r.strategy)
        prompt = tok.apply_chat_template([{"role": "system", "content": system}, {"role": "user", "content": user}],
                                         tokenize=False, add_generation_prompt=True)
        p_ids = tok(prompt, add_special_tokens=False).input_ids[-768:]
        r_ids = tok(r.response + tok.eos_token, add_special_tokens=False).input_ids[:200]
        feats.append({"input_ids": p_ids + r_ids, "attention_mask": [1] * (len(p_ids) + len(r_ids)),
                      "labels": [-100] * len(p_ids) + r_ids})

    args = TrainingArguments(output_dir=str(a.out), num_train_epochs=a.epochs, per_device_train_batch_size=a.bs,
                             gradient_accumulation_steps=4, learning_rate=a.lr, logging_steps=20,
                             save_strategy="no", report_to="none", fp16=torch.cuda.is_available(),
                             remove_unused_columns=False)
    Trainer(model=model, args=args, train_dataset=feats,
            data_collator=DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100)).train()
    model.save_pretrained(a.out)
    print(f"Saved LoRA adapter to {a.out}")
