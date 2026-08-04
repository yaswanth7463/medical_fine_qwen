"""Gradio deployment — Hugging Face QLoRA adapters or local Ollama."""

from __future__ import annotations

import argparse
import logging
import os
import time
from typing import Protocol

import gradio as gr

from config import (
    DEFAULT_ADAPTER_DIR,
    DEFAULT_INFERENCE_BACKEND,
    DEFAULT_MODEL_PATH,
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
    SYSTEM_PROMPT,
)
from ollama_client import OllamaAssistant, ollama_reachable
from utils import detect_hardware, setup_logging

logger = logging.getLogger(__name__)

DISCLAIMER_MD = (
    "### Medical disclaimer\n"
    "This demo is for **educational / research** purposes only. "
    "It is **not** a substitute for professional medical advice, diagnosis, or treatment. "
    "If you think you may be experiencing a medical emergency, call your local emergency number."
)


class Assistant(Protocol):
    def ask(self, query: str, temperature: float = 0.5, max_new_tokens: int = 256) -> str: ...

    def ask_stream(self, query: str, temperature: float = 0.5, max_new_tokens: int = 256): ...


STATUS_READY = (
    "### Status: ✅ Model ready\n"
    "Idle — enter a question and click **Generate**."
)
STATUS_BUFFERING = (
    "### Status: ⏳ Buffering / starting generation…\n"
    "Please wait — loading the first tokens (CPU can take **1–3 minutes**)."
)
STATUS_RUNNING = (
    "### Status: 🔄 Model is generating…\n"
    "Streaming tokens below. Click **Stop** to cancel."
)
STATUS_DONE = (
    "### Status: ✅ Generation finished\n"
    "Ready for another question."
)
STATUS_STOPPED = (
    "### Status: ⏹️ Stopped by user\n"
    "Partial answer kept below (if any)."
)
STATUS_EMPTY = (
    "### Status: ⚠️ Waiting for input\n"
    "Type a medical question first."
)
STATUS_ERROR = (
    "### Status: ❌ Error\n"
    "{detail}"
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Gradio medical assistant")
    p.add_argument(
        "--backend",
        type=str,
        default=DEFAULT_INFERENCE_BACKEND,
        choices=["auto", "hf", "ollama"],
        help="auto: prefer HF if adapters/model exist, else Ollama",
    )
    p.add_argument("--model_path", type=str, default=DEFAULT_MODEL_PATH)
    p.add_argument("--adapter_path", type=str, default=DEFAULT_ADAPTER_DIR)
    p.add_argument("--ollama_base_url", type=str, default=OLLAMA_BASE_URL)
    p.add_argument("--ollama_model", type=str, default=OLLAMA_MODEL)
    p.add_argument("--share", action="store_true", help="Create a public Gradio link")
    p.add_argument("--server_name", type=str, default="127.0.0.1")
    p.add_argument("--server_port", type=int, default=7860)
    p.add_argument("--no_4bit", action="store_true")
    p.add_argument("--log_dir", type=str, default="./outputs/logs")
    return p.parse_args()


def resolve_backend(args: argparse.Namespace) -> str:
    if args.backend != "auto":
        return args.backend

    has_adapter = args.adapter_path and os.path.isfile(
        os.path.join(args.adapter_path, "adapter_config.json")
    )
    has_hf = os.path.isdir(args.model_path) or has_adapter
    if has_hf:
        return "hf"
    if ollama_reachable(args.ollama_base_url):
        logger.info("No local HF adapters found — falling back to Ollama.")
        return "ollama"
    return "hf"


def build_assistant(args: argparse.Namespace) -> tuple[Assistant, str, dict]:
    backend = resolve_backend(args)
    meta = {
        "backend": backend,
        "model_path": args.model_path,
        "adapter_path": args.adapter_path,
        "ollama_model": args.ollama_model,
        "device": "cpu",
        "finetuned": False,
    }

    if backend == "ollama":
        meta["device"] = "ollama-api"
        meta["display_name"] = f"Ollama · {args.ollama_model} (not fine-tuned)"
        return (
            OllamaAssistant(base_url=args.ollama_base_url, model=args.ollama_model),
            backend,
            meta,
        )

    from inference import MedicalAssistant

    hw = detect_hardware()
    use_4bit = (not args.no_4bit) and hw.device == "cuda"
    adapter = (
        args.adapter_path
        if args.adapter_path
        and os.path.isfile(os.path.join(args.adapter_path, "adapter_config.json"))
        else None
    )
    meta["device"] = hw.device
    meta["finetuned"] = adapter is not None
    meta["display_name"] = (
        f"Fine-tuned Qwen2.5-3B + LoRA ({os.path.basename(adapter or '')})"
        if adapter
        else f"Base HF · {args.model_path}"
    )
    if adapter is None:
        logger.warning("No adapter found at %s — using base HF model only.", args.adapter_path)

    return (
        MedicalAssistant(
            base_model_path=args.model_path,
            adapter_path=adapter,
            use_4bit=use_4bit,
        ),
        backend,
        meta,
    )


def create_ui(assistant: Assistant, meta: dict) -> gr.Blocks:
    ft_badge = "🟢 FINE-TUNED" if meta.get("finetuned") else "🟡 BASE (not fine-tuned)"
    header = f"""
# Medical Assistant
### {ft_badge}
| | |
|---|---|
| **Model** | `{meta.get("display_name", "?")}` |
| **Backend** | `{meta.get("backend")}` |
| **Device** | `{meta.get("device")}` |
| **Adapter path** | `{meta.get("adapter_path") if meta.get("finetuned") else "—"}` |

{DISCLAIMER_MD}
"""

    def respond(message: str, temperature: float, max_tokens: int, stream: bool):
        message = (message or "").strip()
        if not message:
            yield STATUS_EMPTY, "⚠️ Please enter a medical question first."
            return

        # Immediate buffering feedback so the UI never looks "dead"
        yield STATUS_BUFFERING, "⏳ Buffering… starting the model (this can take a while on CPU)."
        time.sleep(0.05)

        try:
            if stream:
                started = False
                for partial in assistant.ask_stream(
                    message, temperature=temperature, max_new_tokens=int(max_tokens)
                ):
                    if not started:
                        started = True
                    # Prefix with spinner while streaming
                    body = partial if partial else "…"
                    yield STATUS_RUNNING, f"🔄 {body}"
                final = body if started else "(empty response)"
                # Remove spinner prefix on completion
                if final.startswith("🔄 "):
                    final = final[2:].lstrip()
                yield STATUS_DONE, final
            else:
                yield STATUS_RUNNING, "🔄 Generating full answer (no stream)… please wait."
                ans = assistant.ask(
                    message, temperature=temperature, max_new_tokens=int(max_tokens)
                )
                yield STATUS_DONE, ans or "(empty response)"
        except Exception as exc:
            logger.exception("Generation failed")
            yield STATUS_ERROR.format(detail=str(exc)), f"❌ Error: {exc}"

    css = """
    .status-box textarea, .status-box {
      font-size: 1.05rem !important;
    }
    .gen-btn {
      min-height: 3rem;
      font-size: 1.1rem !important;
    }
    """

    with gr.Blocks(title="Medical Assistant") as demo:
        gr.Markdown(header)
        status = gr.Markdown(STATUS_READY, elem_classes=["status-box"])

        with gr.Row():
            inp = gr.Textbox(
                label="Medical query",
                placeholder="Describe symptoms or ask a general health question...",
                lines=5,
                scale=1,
            )
            out = gr.Textbox(
                label="Model response (⏳ = working, ✅ = done)",
                lines=14,
                scale=1,
            )

        with gr.Row():
            temperature = gr.Slider(0.3, 0.7, value=0.5, step=0.05, label="Temperature")
            max_tokens = gr.Slider(64, 512, value=256, step=32, label="Max new tokens")
            stream = gr.Checkbox(value=True, label="Stream tokens (recommended)")

        with gr.Row():
            btn = gr.Button("▶ Generate", variant="primary", elem_classes=["gen-btn"])
            stop = gr.Button("⏹ Stop", variant="stop", elem_classes=["gen-btn"])
            clear = gr.Button("🧹 Clear", elem_classes=["gen-btn"])

        gr.Markdown(
            "**How to read the UI:**  \n"
            "- Status box turns **⏳ Buffering** then **🔄 Generating** while the model works  \n"
            "- Response shows a **🔄** prefix while streaming  \n"
            "- Click **⏹ Stop** to cancel a long run  \n"
            "- On CPU, first tokens can take **1–3+ minutes** — that is normal"
        )

        run_event = btn.click(
            fn=respond,
            inputs=[inp, temperature, max_tokens, stream],
            outputs=[status, out],
        )
        submit_event = inp.submit(
            fn=respond,
            inputs=[inp, temperature, max_tokens, stream],
            outputs=[status, out],
        )

        def on_stop_status():
            return STATUS_STOPPED

        stop.click(fn=None, cancels=[run_event, submit_event])
        stop.click(fn=on_stop_status, outputs=[status], queue=False)

        def do_clear():
            return STATUS_READY, "", ""

        clear.click(fn=do_clear, outputs=[status, inp, out], queue=False)

        gr.Examples(
            examples=[
                ["I have a sore throat and mild fever for 2 days. What should I monitor?"],
                ["Difference between a cold and flu — high level overview?"],
                ["Tips for remembering to take daily medication?"],
            ],
            inputs=inp,
        )

    return demo, css


def main() -> None:
    args = parse_args()
    setup_logging(args.log_dir, name="app")
    assistant, backend, meta = build_assistant(args)
    logger.info(
        "Starting Gradio | backend=%s finetuned=%s device=%s model=%s",
        backend,
        meta.get("finetuned"),
        meta.get("device"),
        meta.get("display_name"),
    )
    demo, css = create_ui(assistant, meta)
    demo.queue().launch(
        server_name=args.server_name,
        server_port=args.server_port,
        share=args.share,
        css=css,
    )


if __name__ == "__main__":
    main()
