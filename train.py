"""QLoRA fine-tuning with TRL SFTTrainer for local LLaMA 3.2."""

from __future__ import annotations

import argparse
import os
from typing import Optional

import torch
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    EarlyStoppingCallback,
)
from trl import SFTConfig, SFTTrainer

from config import DEFAULT_MAX_SAMPLES, LoraConfigParams, TrainConfig
from data import load_and_prepare_dataset
from utils import (
    detect_hardware,
    ensure_dirs,
    hardware_summary,
    save_json,
    setup_logging,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Fine-tune local LLaMA 3.2 with QLoRA")
    p.add_argument(
        "--model_path",
        type=str,
        default=TrainConfig.model_path,
        help="Local HF model folder or Hub id (default: unsloth/Qwen2.5-3B-Instruct)",
    )
    p.add_argument("--dataset_id", type=str, default=TrainConfig.dataset_id)
    p.add_argument("--output_dir", type=str, default=TrainConfig.output_dir)
    p.add_argument("--adapter_dir", type=str, default=TrainConfig.adapter_dir)
    p.add_argument("--log_dir", type=str, default=TrainConfig.log_dir)
    p.add_argument("--plot_path", type=str, default=TrainConfig.plot_path)
    p.add_argument("--max_seq_length", type=int, default=1024)
    p.add_argument("--num_train_epochs", type=float, default=2.0)
    p.add_argument("--learning_rate", type=float, default=2e-4)
    p.add_argument("--lora_r", type=int, default=16, choices=[8, 16, 32])
    p.add_argument("--lora_alpha", type=int, default=32)
    p.add_argument("--lora_dropout", type=float, default=0.05)
    p.add_argument(
        "--max_samples",
        type=int,
        default=DEFAULT_MAX_SAMPLES,
        help="Limit samples before split sizing (default: 20000). Use 0 for full dataset.",
    )
    p.add_argument("--batch_size", type=int, default=None)
    p.add_argument("--grad_accum", type=int, default=None)
    p.add_argument("--save_steps", type=int, default=200)
    p.add_argument(
        "--resume_from_checkpoint",
        type=str,
        default="auto",
        help=(
            "Resume training: 'auto' (latest checkpoint in output_dir if any), "
            "'true' (HF auto), 'false' (start fresh), or a checkpoint folder path"
        ),
    )
    p.add_argument("--merge_adapters", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def resolve_resume_checkpoint(output_dir: str, resume_arg: str):
    """Map CLI resume flag to a value accepted by Trainer.train()."""
    if resume_arg is None:
        return None
    key = str(resume_arg).strip().lower()
    if key in {"false", "0", "no", "none", ""}:
        return None
    if key in {"true", "1", "yes"}:
        return True
    if key == "auto":
        if not os.path.isdir(output_dir):
            return None
        checkpoints = [
            os.path.join(output_dir, d)
            for d in os.listdir(output_dir)
            if d.startswith("checkpoint-")
            and os.path.isdir(os.path.join(output_dir, d))
        ]
        if not checkpoints:
            return None

        def _step(path: str) -> int:
            try:
                return int(os.path.basename(path).split("-")[-1])
            except ValueError:
                return -1

        latest = max(checkpoints, key=_step)
        return latest
    # Explicit path
    if not os.path.isdir(resume_arg):
        raise FileNotFoundError(f"Checkpoint not found: {resume_arg}")
    return resume_arg


def load_tokenizer(model_path: str):
    from config import HF_TOKEN

    tokenizer = AutoTokenizer.from_pretrained(
        model_path, use_fast=True, token=HF_TOKEN
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    return tokenizer


def load_base_model(
    model_path: str,
    use_4bit: bool,
    dtype_name: str,
    gradient_checkpointing: bool = True,
):
    from config import HF_TOKEN

    torch_dtype = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }[dtype_name]

    quant_config = None
    if use_4bit:
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch_dtype,
        )

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        quantization_config=quant_config,
        device_map="auto" if torch.cuda.is_available() else None,
        torch_dtype=torch_dtype if use_4bit or torch.cuda.is_available() else torch.float32,
        trust_remote_code=True,
        token=HF_TOKEN,
    )

    if use_4bit:
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=gradient_checkpointing
        )
    elif gradient_checkpointing:
        model.gradient_checkpointing_enable()

    model.config.use_cache = False
    return model


def build_lora_config(params: LoraConfigParams) -> LoraConfig:
    return LoraConfig(
        r=params.r,
        lora_alpha=params.lora_alpha,
        lora_dropout=params.lora_dropout,
        bias=params.bias,
        task_type=params.task_type,
        target_modules=params.target_modules,
    )


def formatting_func(example):
    """SFTTrainer formatting: prefer chat template text already in 'text'."""
    if isinstance(example["text"], list):
        return example["text"]
    return example["text"]


def plot_training_curves(log_history: list, plot_path: str, logger) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning("matplotlib not installed; skipping loss plot.")
        return

    train_steps, train_loss = [], []
    eval_steps, eval_loss = [], []
    for row in log_history:
        if "loss" in row and "eval_loss" not in row:
            train_steps.append(row.get("step", len(train_steps)))
            train_loss.append(row["loss"])
        if "eval_loss" in row:
            eval_steps.append(row.get("step", len(eval_steps)))
            eval_loss.append(row["eval_loss"])

    ensure_dirs(os.path.dirname(plot_path) or ".")
    plt.figure(figsize=(9, 5))
    if train_loss:
        plt.plot(train_steps, train_loss, label="train_loss", alpha=0.8)
    if eval_loss:
        plt.plot(eval_steps, eval_loss, label="eval_loss", marker="o")
    plt.xlabel("Training step")
    plt.ylabel("Loss")
    plt.title("Training / Validation Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(plot_path, dpi=150)
    plt.close()
    logger.info("Saved loss plot to %s", plot_path)


def merge_and_save(
    model_path: str,
    adapter_dir: str,
    merged_dir: str,
    use_4bit: bool,
    dtype_name: str,
    logger,
) -> None:
    logger.info("Merging LoRA adapters into base model -> %s", merged_dir)
    # Merge typically needs non-quantized base for clean export
    torch_dtype = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }[dtype_name]
    base = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch_dtype,
        device_map="auto" if torch.cuda.is_available() else None,
        trust_remote_code=True,
    )
    model = PeftModel.from_pretrained(base, adapter_dir)
    merged = model.merge_and_unload()
    ensure_dirs(merged_dir)
    merged.save_pretrained(merged_dir, safe_serialization=True)
    tok = load_tokenizer(model_path)
    tok.save_pretrained(merged_dir)
    logger.info("Merged model saved.")


def train(args: argparse.Namespace) -> None:
    logger = setup_logging(args.log_dir, name="train")
    hw = detect_hardware(preferred_max_seq=args.max_seq_length)
    logger.info("Hardware: %s", hardware_summary(hw))

    max_samples = args.max_samples
    if max_samples == 0:
        max_samples = None  # full dataset
    if hw.device == "cpu" and (max_samples is None or max_samples > hw.max_samples_cpu):
        logger.warning(
            "CPU mode detected. Capping to %d samples for smoke testing "
            "(override later on a GPU machine).",
            hw.max_samples_cpu,
        )
        max_samples = hw.max_samples_cpu


    use_4bit = hw.use_4bit
    if hw.device == "cuda" and hw.vram_gb < 16:
        use_4bit = True
        logger.info("VRAM < 16GB: enforcing 4-bit QLoRA.")

    cfg = TrainConfig(
        model_path=args.model_path,
        dataset_id=args.dataset_id,
        output_dir=args.output_dir,
        adapter_dir=args.adapter_dir,
        log_dir=args.log_dir,
        plot_path=args.plot_path,
        max_seq_length=hw.max_seq_length if args.max_seq_length == 1024 else args.max_seq_length,
        num_train_epochs=args.num_train_epochs,
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.batch_size or hw.per_device_train_batch_size,
        per_device_eval_batch_size=hw.per_device_eval_batch_size,
        gradient_accumulation_steps=args.grad_accum or hw.gradient_accumulation_steps,
        save_steps=args.save_steps,
        max_samples=max_samples,
        seed=args.seed,
        use_4bit=use_4bit,
        bf16=hw.bf16,
        fp16=hw.fp16,
        merge_adapters=args.merge_adapters,
    )

    ensure_dirs(cfg.output_dir, cfg.adapter_dir, cfg.log_dir)
    save_json(
        {"hardware": hw.__dict__, "train_config": cfg.__dict__, "args": vars(args)},
        os.path.join(cfg.log_dir, "run_config.json"),
    )

    if not os.path.exists(cfg.model_path):
        logger.warning(
            "model_path '%s' not found locally. "
            "If this is an HF id, download will be attempted (may need token).",
            cfg.model_path,
        )

    logger.info("Preparing dataset...")
    dataset = load_and_prepare_dataset(
        dataset_id=cfg.dataset_id,
        max_samples=cfg.max_samples,
        seed=cfg.seed,
    )
    save_json(
        {k: len(v) for k, v in dataset.items()},
        os.path.join(cfg.log_dir, "split_sizes.json"),
    )

    tokenizer = load_tokenizer(cfg.model_path)
    model = load_base_model(
        cfg.model_path,
        use_4bit=cfg.use_4bit,
        dtype_name=hw.dtype,
        gradient_checkpointing=cfg.gradient_checkpointing,
    )

    lora_params = LoraConfigParams(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
    )
    peft_config = build_lora_config(lora_params)

    # Attach LoRA; SFTTrainer can also take peft_config directly
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    sft_kwargs = dict(
        output_dir=cfg.output_dir,
        num_train_epochs=cfg.num_train_epochs,
        learning_rate=cfg.learning_rate,
        per_device_train_batch_size=cfg.per_device_train_batch_size,
        per_device_eval_batch_size=cfg.per_device_eval_batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        warmup_ratio=cfg.warmup_ratio,
        weight_decay=cfg.weight_decay,
        logging_steps=cfg.logging_steps,
        logging_dir=cfg.log_dir,
        eval_strategy="steps",
        eval_steps=cfg.eval_steps,
        save_strategy="steps",
        save_steps=cfg.save_steps,
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        bf16=cfg.bf16 and torch.cuda.is_available(),
        fp16=cfg.fp16 and torch.cuda.is_available() and not cfg.bf16,
        gradient_checkpointing=cfg.gradient_checkpointing,
        packing=False,
        dataset_text_field="text",
        report_to="none",
        seed=cfg.seed,
        optim="paged_adamw_8bit" if cfg.use_4bit and torch.cuda.is_available() else "adamw_torch",
        lr_scheduler_type="cosine",
        max_grad_norm=0.3,
    )
    # TRL / transformers version compatibility for eval strategy key
    if "eval_strategy" in sft_kwargs:
        try:
            SFTConfig(**{**sft_kwargs, "max_length": cfg.max_seq_length})
        except TypeError as e:
            if "eval_strategy" in str(e) or "unexpected" in str(e).lower():
                sft_kwargs.pop("eval_strategy", None)
                sft_kwargs["evaluation_strategy"] = "steps"

    # TRL version compatibility: max_length (new) vs max_seq_length (older)
    try:
        sft_args = SFTConfig(**sft_kwargs, max_length=cfg.max_seq_length)
    except TypeError:
        try:
            sft_args = SFTConfig(**sft_kwargs, max_seq_length=cfg.max_seq_length)
        except TypeError:
            try:
                sft_args = SFTConfig(**sft_kwargs)
            except TypeError:
                # Last resort: older evaluation_strategy naming
                sft_kwargs.pop("eval_strategy", None)
                sft_kwargs["evaluation_strategy"] = "steps"
                sft_args = SFTConfig(**sft_kwargs, max_seq_length=cfg.max_seq_length)

    trainer_kwargs = dict(
        model=model,
        args=sft_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
    )
    try:
        trainer = SFTTrainer(**trainer_kwargs, processing_class=tokenizer)
    except TypeError:
        trainer = SFTTrainer(**trainer_kwargs, tokenizer=tokenizer)

    # Optional early stop if enough steps
    try:
        trainer.add_callback(
            EarlyStoppingCallback(early_stopping_patience=3, early_stopping_threshold=0.0)
        )
    except Exception:
        pass

    logger.info("Starting training...")
    resume_ckpt = resolve_resume_checkpoint(
        cfg.output_dir, getattr(args, "resume_from_checkpoint", "auto")
    )
    if resume_ckpt:
        logger.info("Resuming from checkpoint: %s", resume_ckpt)
    else:
        logger.info("No checkpoint found (or resume disabled) — training from scratch.")
    train_result = trainer.train(resume_from_checkpoint=resume_ckpt)
    logger.info("Train metrics: %s", train_result.metrics)

    # Final eval
    eval_metrics = trainer.evaluate()
    logger.info("Validation metrics: %s", eval_metrics)
    save_json(
        {"train": train_result.metrics, "eval": eval_metrics},
        os.path.join(cfg.log_dir, "metrics.json"),
    )

    # Save adapters + tokenizer
    logger.info("Saving LoRA adapters to %s", cfg.adapter_dir)
    trainer.model.save_pretrained(cfg.adapter_dir)
    tokenizer.save_pretrained(cfg.adapter_dir)
    trainer.save_model(cfg.output_dir)
    tokenizer.save_pretrained(cfg.output_dir)

    # Persist trainer state / logs for plotting
    save_json(trainer.state.log_history, os.path.join(cfg.log_dir, "trainer_log_history.json"))
    plot_training_curves(trainer.state.log_history, cfg.plot_path, logger)

    if cfg.merge_adapters:
        merge_and_save(
            model_path=cfg.model_path,
            adapter_dir=cfg.adapter_dir,
            merged_dir=os.path.join(cfg.output_dir, "merged"),
            use_4bit=cfg.use_4bit,
            dtype_name=hw.dtype,
            logger=logger,
        )

    logger.info("Done. Adapters: %s | Plot: %s", cfg.adapter_dir, cfg.plot_path)


def main() -> None:
    args = parse_args()
    train(args)


if __name__ == "__main__":
    main()
