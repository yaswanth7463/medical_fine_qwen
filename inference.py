"""Inference helpers for the fine-tuned medical LLaMA 3.2 (QLoRA)."""

from __future__ import annotations

import logging
from typing import Generator, Optional

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TextIteratorStreamer
from threading import Thread

from config import SYSTEM_PROMPT, GenConfig

logger = logging.getLogger(__name__)


def _torch_dtype():
    if torch.cuda.is_available():
        if torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16
    return torch.float32


def load_tokenizer(model_path: str):
    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"  # better for decoder-only generation
    return tokenizer


def load_model_for_inference(
    base_model_path: str,
    adapter_path: Optional[str] = None,
    use_4bit: bool = True,
):
    """Load base (optionally 4-bit) + optional LoRA adapters for efficient inference."""
    dtype = _torch_dtype()
    quant = None
    if use_4bit and torch.cuda.is_available():
        quant = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        )

    model = AutoModelForCausalLM.from_pretrained(
        base_model_path,
        quantization_config=quant,
        device_map="auto" if torch.cuda.is_available() else None,
        torch_dtype=dtype if torch.cuda.is_available() else torch.float32,
        trust_remote_code=True,
    )

    if adapter_path:
        logger.info("Loading LoRA adapters from %s", adapter_path)
        model = PeftModel.from_pretrained(model, adapter_path)

    model.eval()
    return model


def build_prompt(user_query: str, use_chat_template: bool, tokenizer) -> str:
    """Build prompt with medical disclaimer system message."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_query},
    ]
    if use_chat_template and hasattr(tokenizer, "apply_chat_template"):
        try:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception:
            pass

    # Fallback to the project instruction tag format
    return (
        f"<|system|>\n{SYSTEM_PROMPT}\n"
        f"<|user|>\n{user_query}\n"
        f"<|assistant|>\n"
    )


def generate_response(
    model,
    tokenizer,
    user_query: str,
    gen_cfg: Optional[GenConfig] = None,
) -> str:
    gen_cfg = gen_cfg or GenConfig()
    prompt = build_prompt(user_query, use_chat_template=True, tokenizer=tokenizer)
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048)
    device = next(model.parameters()).device
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=gen_cfg.max_new_tokens,
            temperature=max(gen_cfg.temperature, 1e-5),
            top_p=gen_cfg.top_p,
            do_sample=gen_cfg.do_sample and gen_cfg.temperature > 0,
            repetition_penalty=gen_cfg.repetition_penalty,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    new_tokens = outputs[0][inputs["input_ids"].shape[-1] :]
    text = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
    return text


def stream_response(
    model,
    tokenizer,
    user_query: str,
    gen_cfg: Optional[GenConfig] = None,
) -> Generator[str, None, None]:
    """Yield partial text for Gradio streaming."""
    gen_cfg = gen_cfg or GenConfig()
    prompt = build_prompt(user_query, use_chat_template=True, tokenizer=tokenizer)
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048)
    device = next(model.parameters()).device
    inputs = {k: v.to(device) for k, v in inputs.items()}

    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    gen_kwargs = dict(
        **inputs,
        streamer=streamer,
        max_new_tokens=gen_cfg.max_new_tokens,
        temperature=max(gen_cfg.temperature, 1e-5),
        top_p=gen_cfg.top_p,
        do_sample=gen_cfg.do_sample and gen_cfg.temperature > 0,
        repetition_penalty=gen_cfg.repetition_penalty,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )

    thread = Thread(target=model.generate, kwargs=gen_kwargs)
    thread.start()

    accumulated = ""
    for piece in streamer:
        accumulated += piece
        yield accumulated
    thread.join()


class MedicalAssistant:
    """Thin wrapper used by Gradio and eval scripts."""

    def __init__(
        self,
        base_model_path: str,
        adapter_path: Optional[str] = None,
        use_4bit: bool = True,
    ):
        self.tokenizer = load_tokenizer(adapter_path or base_model_path)
        # Prefer tokenizer from adapter dir if saved there; else base
        try:
            self.tokenizer = load_tokenizer(base_model_path)
            if adapter_path:
                # adapter dir may also contain tokenizer files
                from pathlib import Path

                if (Path(adapter_path) / "tokenizer_config.json").exists():
                    self.tokenizer = load_tokenizer(adapter_path)
        except Exception:
            self.tokenizer = load_tokenizer(base_model_path)

        self.model = load_model_for_inference(
            base_model_path=base_model_path,
            adapter_path=adapter_path,
            use_4bit=use_4bit,
        )

    def ask(self, query: str, temperature: float = 0.5, max_new_tokens: int = 256) -> str:
        cfg = GenConfig(temperature=temperature, max_new_tokens=max_new_tokens)
        return generate_response(self.model, self.tokenizer, query, cfg)

    def ask_stream(
        self, query: str, temperature: float = 0.5, max_new_tokens: int = 256
    ) -> Generator[str, None, None]:
        cfg = GenConfig(temperature=temperature, max_new_tokens=max_new_tokens)
        yield from stream_response(self.model, self.tokenizer, query, cfg)
