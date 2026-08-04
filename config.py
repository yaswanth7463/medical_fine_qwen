"""Central configuration defaults for medical QLoRA fine-tuning."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


def _load_dotenv(path: str = ".env") -> None:
    """Lightweight .env loader (no extra dependency). Does not override existing env."""
    env_path = Path(path)
    if not env_path.is_file():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


_load_dotenv()


# Medical safety system prompt (always injected)
SYSTEM_PROMPT = (
    "You are a helpful medical assistant. Provide cautious, evidence-informed "
    "guidance. This is not a substitute for professional medical advice, diagnosis, "
    "or treatment. Encourage users to consult a qualified clinician for personal "
    "medical decisions. If a situation sounds urgent, advise seeking emergency care. "
    "Keep answers concise and avoid overly confident claims."
)

DEFAULT_DATASET_ID = "ruslanmv/ai-medical-chatbot"
# Hugging Face model id (or local folder of HF weights)
DEFAULT_MODEL_PATH = os.environ.get(
    "MODEL_ID",
    os.environ.get("LLAMA_MODEL_PATH", "unsloth/Qwen2.5-3B-Instruct"),
)
# Optional Hub token: set via env / .env — never hardcode secrets in source
HF_TOKEN = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")

# Default training subset size (None = full cleaned set after split)
DEFAULT_MAX_SAMPLES = int(os.environ.get("MAX_SAMPLES", "20000"))

# Ollama OpenAI-compatible API (inference / Gradio only — not for HF QLoRA training)
OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434/v1")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "llama3.2:latest")
DEFAULT_INFERENCE_BACKEND = os.environ.get("INFERENCE_BACKEND", "auto")  # auto|hf|ollama

DEFAULT_OUTPUT_DIR = "./outputs/medical-qwen25-qlora"
DEFAULT_ADAPTER_DIR = "./outputs/adapters"
DEFAULT_LOG_DIR = "./outputs/logs"
DEFAULT_PLOT_PATH = "./outputs/plots/val_loss.png"

# Split ratios when only a train split exists
TRAIN_RATIO = 0.80
VAL_RATIO = 0.10
TEST_RATIO = 0.10
SEED = 42


@dataclass
class LoraConfigParams:
    r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    bias: str = "none"
    task_type: str = "CAUSAL_LM"
    target_modules: list[str] = field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )


@dataclass
class TrainConfig:
    model_path: str = DEFAULT_MODEL_PATH
    dataset_id: str = DEFAULT_DATASET_ID
    output_dir: str = DEFAULT_OUTPUT_DIR
    adapter_dir: str = DEFAULT_ADAPTER_DIR
    log_dir: str = DEFAULT_LOG_DIR
    plot_path: str = DEFAULT_PLOT_PATH

    max_seq_length: int = 1024
    num_train_epochs: float = 2.0
    learning_rate: float = 2e-4
    per_device_train_batch_size: int = 1
    per_device_eval_batch_size: int = 1
    gradient_accumulation_steps: int = 8
    warmup_ratio: float = 0.03
    weight_decay: float = 0.01
    logging_steps: int = 10
    eval_steps: int = 100
    save_steps: int = 200
    max_samples: Optional[int] = DEFAULT_MAX_SAMPLES  # e.g. 20000; None = full
    seed: int = SEED

    # Hardware-derived
    use_4bit: bool = True
    bf16: bool = False
    fp16: bool = True
    gradient_checkpointing: bool = True
    merge_adapters: bool = False


@dataclass
class GenConfig:
    temperature: float = 0.5
    max_new_tokens: int = 256
    top_p: float = 0.9
    do_sample: bool = True
    repetition_penalty: float = 1.05
