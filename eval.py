"""Evaluation: val/test loss + qualitative before/after generation samples."""

from __future__ import annotations

import argparse
import json
import logging
import os

from config import DEFAULT_ADAPTER_DIR, DEFAULT_LOG_DIR, DEFAULT_MODEL_PATH
from data import load_and_prepare_dataset
from inference import MedicalAssistant
from utils import detect_hardware, ensure_dirs, save_json, setup_logging

logger = logging.getLogger(__name__)

DEFAULT_PROBES = [
    "I have had a mild headache for two days. What should I do?",
    "What are common symptoms of seasonal allergies?",
    "I feel anxious before medical appointments. Any coping tips?",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate medical fine-tuned model")
    p.add_argument("--model_path", type=str, default=DEFAULT_MODEL_PATH)
    p.add_argument("--adapter_path", type=str, default=DEFAULT_ADAPTER_DIR)
    p.add_argument("--dataset_id", type=str, default="ruslanmv/ai-medical-chatbot")
    p.add_argument("--log_dir", type=str, default=DEFAULT_LOG_DIR)
    p.add_argument("--max_samples", type=int, default=200)
    p.add_argument("--num_qualitative", type=int, default=5)
    p.add_argument("--skip_base_compare", action="store_true")
    p.add_argument("--temperature", type=float, default=0.5)
    p.add_argument("--max_new_tokens", type=int, default=256)
    return p.parse_args()


def compute_perplexity_like_loss(
    model,
    tokenizer,
    texts: list[str],
    max_length: int = 1024,
) -> float:
    """Mean NLL loss over texts (teacher-forcing)."""
    import torch

    model.eval()
    losses = []
    for text in texts:
        enc = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=max_length,
        )
        device = next(model.parameters()).device
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.inference_mode():
            out = model(**enc, labels=enc["input_ids"])
            losses.append(float(out.loss.detach().cpu()))
    return sum(losses) / max(len(losses), 1)


def qualitative_samples(
    assistant: MedicalAssistant,
    probes: list[str],
    temperature: float,
    max_new_tokens: int,
) -> list[dict]:
    rows = []
    for q in probes:
        ans = assistant.ask(q, temperature=temperature, max_new_tokens=max_new_tokens)
        rows.append({"query": q, "response": ans})
        logger.info("Q: %s\nA: %s\n", q, ans[:500])
    return rows


def main() -> None:
    import torch

    args = parse_args()
    log = setup_logging(args.log_dir, name="eval")
    hw = detect_hardware()
    use_4bit = hw.use_4bit and hw.device == "cuda"

    ensure_dirs(args.log_dir)
    dataset = load_and_prepare_dataset(
        dataset_id=args.dataset_id,
        max_samples=args.max_samples,
    )

    val_texts = dataset["validation"]["text"][: args.max_samples]
    test_texts = dataset["test"]["text"][: args.max_samples]

    results: dict = {"hardware": hw.__dict__}

    adapter = args.adapter_path if os.path.isdir(args.adapter_path) else None
    if adapter is None:
        log.warning("Adapter path missing (%s). Evaluating base model only.", args.adapter_path)

    ft = MedicalAssistant(
        base_model_path=args.model_path,
        adapter_path=adapter,
        use_4bit=use_4bit,
    )

    log.info("Computing validation loss (fine-tuned)...")
    results["finetuned_val_loss"] = compute_perplexity_like_loss(
        ft.model, ft.tokenizer, val_texts
    )
    log.info("Computing test loss (fine-tuned)...")
    results["finetuned_test_loss"] = compute_perplexity_like_loss(
        ft.model, ft.tokenizer, test_texts
    )

    held_out = []
    for i in range(min(args.num_qualitative, len(dataset["test"]))):
        q = dataset["test"][i]["input"]
        gold = dataset["test"][i]["output"]
        pred = ft.ask(q, temperature=args.temperature, max_new_tokens=args.max_new_tokens)
        held_out.append({"query": q, "gold": gold, "prediction": pred})
    results["held_out_examples"] = held_out

    results["probe_examples_finetuned"] = qualitative_samples(
        ft,
        DEFAULT_PROBES,
        temperature=args.temperature,
        max_new_tokens=args.max_new_tokens,
    )

    if not args.skip_base_compare:
        log.info("Loading base model for before/after comparison...")
        del ft
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        base = MedicalAssistant(
            base_model_path=args.model_path,
            adapter_path=None,
            use_4bit=use_4bit,
        )
        results["probe_examples_base"] = qualitative_samples(
            base,
            DEFAULT_PROBES,
            temperature=args.temperature,
            max_new_tokens=args.max_new_tokens,
        )
        results["base_val_loss"] = compute_perplexity_like_loss(
            base.model, base.tokenizer, val_texts
        )
        results["base_test_loss"] = compute_perplexity_like_loss(
            base.model, base.tokenizer, test_texts
        )

    out_path = os.path.join(args.log_dir, "eval_results.json")
    save_json(results, out_path)
    log.info("Saved evaluation results to %s", out_path)
    print(json.dumps({k: results[k] for k in results if "example" not in k}, indent=2))


if __name__ == "__main__":
    main()
