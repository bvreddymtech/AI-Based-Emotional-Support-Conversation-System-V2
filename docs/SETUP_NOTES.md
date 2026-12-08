# AI-Based Emotional Support Conversation System
**Batch CSM-B4** - Katragadda Maheeja, Kotte Komali, Nandru Teja, Nainaru Sandeep

> **Scope / disclaimer:** non-clinical conversational emotional support and research-based evaluation only.
> The system does **not** diagnose, treat, or replace professional counsellors. A safety layer detects
> crisis language and redirects to professional help.

## Research question
Does **explicit emotion and support-strategy awareness** improve the quality of LLM emotional-support
responses (relevance, empathy, appropriateness, strategy alignment, safety) and reduce **strategy preference
bias** (Kang et al., ACL 2024) compared with a plain LLM baseline?

## Pipeline
```
user message + history
   -> Safety check (crisis rules) --crisis--> safe referral message
   -> Emotion analyser (HF emotion model)
   -> Strategy selector (fine-tuned RoBERTa | LLM planner | heuristic)
   -> Response generator (LLM: API or local Hugging Face, optional LoRA)
   -> Output scope check (no diagnosis / dosage advice)
```

### Experiment variants (ablation)
| Variant | Emotion | Strategy |
|---|---|---|
| A_baseline | no | no |
| B_emotion | predicted | no |
| C_strategy | no | predicted |
| D_emotion_strategy (full system) | predicted | predicted |
| E_oracle_strategy (upper bound) | yes | gold ESConv strategy |

## Project structure
```
src/            config, data, emotion, strategy, llm backends, prompts, safety, pipeline, metrics
scripts/        download_data, prepare_data, train_strategy, finetune_llm_lora, run_experiments, evaluate, chat_cli
app.py          Gradio demo
tests/          offline smoke tests (pytest)
docs/           report template, ethics notes, 13-week plan
results/        generated outputs, tables, plots (created when you run)
```

## Setup
```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env     # add API key if you use an API model (or export the variables)
```
On Google Colab: upload the folder (or clone your repo), run `pip install -r requirements.txt`, choose a GPU runtime.

## Run order
```bash
# 0. sanity check (offline, no GPU, uses a mock LLM)
pytest -q

# 1. data
python scripts/download_data.py
python scripts/prepare_data.py            # splits by conversation, prints stats, saves results/data_stats.png

# 2. strategy classifier (GPU recommended, ~10-20 min on Colab T4)
python scripts/train_strategy.py --epochs 4

# 3. (optional) LoRA-finetune an open LLM so it follows emotion/strategy conditioning
python scripts/finetune_llm_lora.py --model Qwen/Qwen2.5-1.5B-Instruct --max-train 3000

# 4. generate responses for all variants A-E
python scripts/run_experiments.py --llm openai:gpt-4o-mini --planner classifier --n 200
#   other LLM options:
#   --llm anthropic:claude-sonnet-5-5                   (needs ANTHROPIC_API_KEY)
#   --llm hf:Qwen/Qwen2.5-3B-Instruct                   (local, 4-bit on GPU)
#   --llm "hf:Qwen/Qwen2.5-1.5B-Instruct@models/lora_llm"   (your LoRA adapter)
#   OPENAI_BASE_URL=https://api.groq.com/openai/v1 --llm openai:llama-3.1-8b-instant   (Groq / Ollama / Gemini)

# 5. evaluate (use a STRONG model as judge; ideally different from the generator)
python scripts/evaluate.py --judge openai:gpt-4o --bertscore
#   -> results/summary.csv, summary.md, comparison.png, significance_vs_baseline.json

# 6. demo
python app.py --llm openai:gpt-4o-mini --planner classifier
```
Quick offline test of everything (numbers are meaningless with the mock model):
```bash
python scripts/run_experiments.py --llm mock --planner heuristic --n 30 --no-emotion-model
python scripts/evaluate.py --judge mock
python app.py --llm mock --planner heuristic --no-emotion-model
```

## Metrics reported
| Aspect | Metric |
|---|---|
| Strategy selection | accuracy, macro-F1 vs gold ESConv strategy |
| Strategy alignment | `follow_rate` (generated reply uses the instructed strategy, labelled by an LLM) |
| Preference bias | entropy of generated-strategy distribution (max 3.0 bits), top-strategy share, KL vs gold |
| Text quality | BLEU-1/2/4, ROUGE-L, BERTScore, Distinct-1/2, length |
| Empathy / relevance / appropriateness / safety | LLM-as-judge 1-5 rubric |
| Significance | paired Wilcoxon test vs baseline |
| Qualitative | human rating (50-100 responses, Google Form) + error analysis -> see `docs/REPORT_TEMPLATE.md` |

## Data
ESConv (Liu et al., ACL 2021), 1,300 conversations, 8 strategies, from
https://github.com/thu-coai/Emotional-Support-Conversation (CC BY-NC 4.0; downloaded by script, not bundled).
Splits are 80/10/10 **by conversation** (seed 42) to prevent leakage. Conversations with no drop in seeker
emotion intensity or low empathy/relevance ratings are flagged `unsuccessful` (use them for error analysis;
the LoRA script trains only on successful ones).

## Honest limitations to report
- ESConv is crowd-worker English dialogue; results may not generalise to real users or other cultures/languages.
- LLM-as-judge has biases; combine with human evaluation. BLEU/ROUGE correlate weakly with empathy.
- A rule-based crisis detector has false negatives; it is a safety net, not a guarantee.
- Not clinically validated. Do not deploy to vulnerable users.
