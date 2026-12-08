"""Gradio demo:  python app.py --llm openai:gpt-4o-mini --planner classifier
Add --planner heuristic --llm mock for an offline UI test."""
import argparse
import gradio as gr

from src.config import MODELS, VARIANTS
from src.emotion import EmotionAnalyzer
from src.llm import get_llm
from src.pipeline import ChatSession, SupportPipeline
from src.safety import DISCLAIMER
from src.strategy import HeuristicSelector, LLMPlanner, StrategyClassifier


def build(args):
    llm = get_llm(args.llm)
    emo = EmotionAnalyzer("lexicon" if args.no_emotion_model else "hf")
    sel = {"classifier": lambda: StrategyClassifier.load(args.clf_dir), "heuristic": HeuristicSelector,
           "llm": lambda: LLMPlanner(llm)}[args.planner]()
    return SupportPipeline(llm, emo, sel)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", default="mock")
    ap.add_argument("--planner", default="heuristic", choices=["classifier", "heuristic", "llm"])
    ap.add_argument("--clf-dir", default=str(MODELS / "strategy_clf"))
    ap.add_argument("--no-emotion-model", action="store_true")
    ap.add_argument("--share", action="store_true")
    args = ap.parse_args()
    pipe = build(args)

    def respond(msg, history, variant, state):
        if state is None or state.get("variant") != variant:
            state = {"variant": variant, "session": ChatSession(pipe, variant)}
        out = state["session"].send(msg)
        info = ("CRISIS SAFETY RESPONSE" if out["crisis"] else
                f"emotion: {out['emotion']} | strategy: {out['strategy']}")
        return out["response"], info, state

    with gr.Blocks(title="AI Emotional Support Conversation System") as demo:
        gr.Markdown("# AI-Based Emotional Support Conversation System\n" + f"*{DISCLAIMER}*")
        variant = gr.Dropdown(list(VARIANTS), value="D_emotion_strategy", label="Pipeline variant")
        chat = gr.Chatbot(height=380)
        info = gr.Textbox(label="Detected emotion / chosen strategy", interactive=False)
        box = gr.Textbox(placeholder="Share what's on your mind...", label="Your message")
        state = gr.State(None)

        def step(msg, hist, variant, state):
            reply, i, state = respond(msg, hist, variant, state)
            hist = (hist or []) + [{"role": "user", "content": msg}, {"role": "assistant", "content": reply}]
            return "", hist, i, state

        box.submit(step, [box, chat, variant, state], [box, chat, info, state])
        gr.Button("Clear").click(lambda: ([], "", None), None, [chat, info, state])
    demo.launch(share=args.share)
