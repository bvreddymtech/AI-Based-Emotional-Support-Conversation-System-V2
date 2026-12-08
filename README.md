# AI-Based Emotional Support Conversation System

Research-oriented major project · Batch **CSM-B4** · Dept. of CSE (AI & ML), VVIT · 2023-27

> **Research question.** Does explicit emotional-state and support-strategy awareness improve LLM emotional-support responses compared with direct LLM generation?
>
> **Scope.** Non-clinical conversational support only. The system does not diagnose, treat, or replace professional counsellors. See [`abstract.md`](abstract.md).

## Team

| Role | Name | Regd. No. | GitHub |
|---|---|---|---|
| Project guide (repository owner) | Mr. B. Venkateswara Reddy | n/a | [@bvreddymtech](https://github.com/bvreddymtech) |
| Team lead | Katragadda Maheeja | 23BQ1A4276 | [@Maheejachowdary](https://github.com/Maheejachowdary) |
| Member | Kotte Komali | 23BQ1A4290 | [@komalikotte-ai](https://github.com/komalikotte-ai) |
| Member | Nandru Teja | 23BQ1A42C5 | [@tejanandru-79](https://github.com/tejanandru-79) |
| Member | Nainaru Sandeep | 23BQ1A42C0 | _GitHub handle to be added_ |

## Approach

```
user message -> safety check -> emotion analysis -> strategy selection -> LLM -> scope check -> reply
```

Variants compared in the experiments:

| Variant | Emotion | Strategy |
|---|---|---|
| A_baseline | no | no |
| B_emotion | predicted | no |
| C_strategy | no | predicted |
| D_emotion_strategy | predicted | predicted (classifier) |
| E_oracle_strategy | predicted | gold human strategy (upper bound) |

- **Data:** ESConv (1,300 conversations, 8 strategies) with the official split (seed 13: 910 / 195 / 195 conversations). FailedESConv (196 conversations) is planned.
- **Emotion:** `j-hartmann/emotion-english-distilroberta-base`.
- **Strategy classifier:** fine-tuned `roberta-base`, class-weighted loss.
- **LLM:** Groq `openai/gpt-oss-20b`. **Judge:** `openai/gpt-oss-120b`.
- **Metrics:** LLM-judge (relevance, empathy, appropriateness, strategy alignment, safety), strategy entropy and KL vs human strategy mix, follow rate, BLEU, ROUGE-L, METEOR, Distinct-n, Wilcoxon test.

## Status (Review 2)

| Item | State |
|---|---|
| Pipeline, safety filter, demo app | working |
| Official split and strategy classifier (test accuracy 27.9%, macro-F1 26.4%) | done |
| Pilot experiment, n = 50 per variant (A, D, E) | done; **pilot only**, not significant for D (p = 0.22), significant for E (p = 0.0007) |
| Variant B and C, larger n, human evaluation | planned |
| FailedESConv, Skill Bank, retrieval (ESC-Skills extension) | planned, not started |

## Quick start (Windows, Python 3.12)

```powershell
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env        # then add your own GROQ key; never commit .env
python scripts/download_data.py
python scripts/prepare_data.py
python -m pytest -q
python app.py                 # demo at http://127.0.0.1:7860
```

Train the classifier (GPU recommended): `python scripts/train_strategy.py --epochs 4`

Generate and evaluate:

```powershell
python scripts/run_experiments.py --llm openai:openai/gpt-oss-20b --planner classifier --clf-dir models/strategy_clf --split test --n 50 --variants A_baseline D_emotion_strategy E_oracle_strategy --tag final
python scripts/evaluate.py --gen-dir results/gen_final --judge openai:openai/gpt-oss-120b --out results/eval_final --meteor
```

## Repository layout

```
src/        pipeline, data, strategy, metrics, safety, LLM backends
scripts/    prepare_data, train_strategy, run_experiments, evaluate, chat_cli
tests/      unit tests (data split, safety, metrics)
docs/       project notes, math notebook (docs/math/), novelty search log
app.py      Gradio demo
```

## Team workflow

The guide owns the repository. Members: fork, clone, create a branch, commit under your own account, push, open a pull request. The guide merges.

## Safety note

Replies are non-clinical. Crisis-language messages are handled by a rule-based safety layer that responds supportively and points to trusted people and professionals. Secrets such as `.env` and API keys, model weights, and raw data are excluded by `.gitignore`.
