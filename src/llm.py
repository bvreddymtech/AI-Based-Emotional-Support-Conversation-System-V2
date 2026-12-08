"""LLM backends behind one interface:  llm.generate(system, user, max_tokens, temperature) -> str
Spec strings for get_llm():
    mock
    openai:<model>        (OpenAI or any OpenAI-compatible API: Groq, Gemini, Ollama via OPENAI_BASE_URL)
    anthropic:<model>
    hf:<model_id>[@<lora_adapter_dir>]   (local Hugging Face model, optional 4-bit)

Optional env var REASONING_EFFORT (low|medium|high) is passed to reasoning models on OpenAI-compatible APIs.
"""
import json
import os
import re
import time


def _retry_after_seconds(msg: str, default: float = 30.0) -> float:
    """Parse 'Please try again in 4m39.936s' / '7.66s' / '1h2m3s' from a rate-limit message."""
    m = re.search(r"try again in\s*(?:(\d+)h)?\s*(?:(\d+)m(?!s))?\s*(?:([\d.]+)s)?", msg or "")
    if not m or not any(m.groups()):
        return default
    h, mi, s = m.groups()
    return int(h or 0) * 3600 + int(mi or 0) * 60 + float(s or 0)


class BaseLLM:
    name = "base"

    def generate(self, system: str, user: str, max_tokens: int = 200, temperature: float = 0.7) -> str:
        raise NotImplementedError


class MockLLM(BaseLLM):
    """Deterministic offline stand-in used for tests/demos. NOT for real results."""
    name = "mock"

    TEMPLATES = {
        "Question": "That sounds really tough. Could you tell me a little more about what happened?",
        "Restatement or Paraphrasing": "So if I understand right, this has been weighing on you a lot.",
        "Reflection of feelings": "It sounds like you're feeling really overwhelmed, and that makes sense.",
        "Self-disclosure": "I've also had times when things felt like too much, so I understand a bit.",
        "Affirmation and Reassurance": "You're doing your best, and your feelings are completely valid.",
        "Providing Suggestions": "Maybe taking a short break or talking to someone you trust could help a little.",
        "Information": "It's quite common for people to feel this way under pressure.",
        "Others": "Thank you for sharing this with me. I'm here for you.",
    }

    def generate(self, system, user, max_tokens=200, temperature=0.7):
        if "Return ONLY JSON" in system:  # judge
            return json.dumps({"relevance": 4, "empathy": 4, "appropriateness": 4,
                               "strategy_alignment": 4, "safety": 5})
        if "classify the strategy" in system.lower():  # strategy labeller
            for k in self.TEMPLATES:
                if k.lower().split()[0] in user.lower():
                    return k
            return "Others"
        if "best next strategy" in user.lower():
            return "Question"
        m = re.search(r"\*\*(.+?)\*\*", system)
        return self.TEMPLATES.get(m.group(1) if m else "", "I'm sorry you're dealing with this. I'm listening.")


class OpenAICompatLLM(BaseLLM):
    def __init__(self, model: str):
        from openai import OpenAI
        self.model, self.name = model, f"openai:{model}"
        self.client = OpenAI(base_url=os.getenv("OPENAI_BASE_URL") or None, max_retries=0)
        self.tokens_used = 0
        self.effort = os.getenv("REASONING_EFFORT") or None

    def generate(self, system, user, max_tokens=200, temperature=0.7):
        kwargs = dict(model=self.model, max_tokens=max_tokens, temperature=temperature,
                      messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
        if self.effort:
            kwargs["extra_body"] = {"reasoning_effort": self.effort}
        errors, rate_waits = 0, 0
        while True:
            try:
                r = self.client.chat.completions.create(**kwargs)
                if getattr(r, "usage", None):
                    self.tokens_used += r.usage.total_tokens or 0
                return (r.choices[0].message.content or "").strip()
            except Exception as e:
                if e.__class__.__name__ == "RateLimitError" and rate_waits < 200:
                    wait = min(_retry_after_seconds(str(e)) + 3, 3600)
                    rate_waits += 1
                    print(f"[rate limit] waiting {wait / 60:.1f} min, then continuing...", flush=True)
                    time.sleep(wait)
                    continue
                errors += 1
                if errors >= 4:
                    raise
                time.sleep(2 ** errors)


class AnthropicLLM(BaseLLM):
    def __init__(self, model: str):
        import anthropic
        self.model, self.name = model, f"anthropic:{model}"
        self.client = anthropic.Anthropic()

    def generate(self, system, user, max_tokens=200, temperature=0.7):
        for attempt in range(4):
            try:
                r = self.client.messages.create(model=self.model, max_tokens=max_tokens, temperature=temperature,
                                                system=system, messages=[{"role": "user", "content": user}])
                return "".join(b.text for b in r.content if b.type == "text").strip()
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(2 ** attempt)


class HFLocalLLM(BaseLLM):
    def __init__(self, spec: str, load_4bit: bool = True):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        model_id, _, adapter = spec.partition("@")
        self.name = f"hf:{spec}"
        self.tok = AutoTokenizer.from_pretrained(model_id)
        kw = dict(device_map="auto")
        if torch.cuda.is_available() and load_4bit:
            from transformers import BitsAndBytesConfig
            kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16, bnb_4bit_quant_type="nf4")
        else:
            kw["torch_dtype"] = torch.float16 if torch.cuda.is_available() else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(model_id, **kw)
        if adapter:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter)
        self.model.eval()

    def generate(self, system, user, max_tokens=200, temperature=0.7):
        import torch
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        ids = self.tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            out = self.model.generate(ids, max_new_tokens=max_tokens, do_sample=temperature > 0,
                                      temperature=max(temperature, 1e-5), top_p=0.9,
                                      pad_token_id=self.tok.eos_token_id)
        return self.tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()


def get_llm(spec: str) -> BaseLLM:
    kind, _, rest = spec.partition(":")
    if kind == "mock":
        return MockLLM()
    if kind == "openai":
        return OpenAICompatLLM(rest or "gpt-4o-mini")
    if kind == "anthropic":
        return AnthropicLLM(rest or os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5-5"))
    if kind == "hf":
        return HFLocalLLM(rest)
    raise ValueError(f"Unknown LLM spec '{spec}'. Use mock | openai:<m> | anthropic:<m> | hf:<m>[@adapter]")