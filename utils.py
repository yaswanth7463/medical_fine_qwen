"""Hardware detection and shared helpers."""

from __future__ import annotations

import json
import logging
import os
from dataclasses import asdict, dataclass
from typing import Any, Optional

logger = logging.getLogger(__name__)


@dataclass
class HardwareProfile:
    device: str  # "cuda" | "cpu" | "mps"
    gpu_name: Optional[str]
    vram_gb: float
    use_4bit: bool
    dtype: str  # "bfloat16" | "float16" | "float32"
    bf16: bool
    fp16: bool
    per_device_train_batch_size: int
    per_device_eval_batch_size: int
    gradient_accumulation_steps: int
    max_seq_length: int
    max_samples_cpu: int
    notes: str


def detect_hardware(preferred_max_seq: int = 1024) -> HardwareProfile:
    """Auto-detect GPU/VRAM and choose safe QLoRA defaults."""
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("PyTorch is required. Install requirements.txt first.") from exc

    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        vram_gb = props.total_memory / (1024**3)
        gpu_name = props.name
        bf16_ok = torch.cuda.is_bf16_supported()

        # Enforce 4-bit QLoRA especially under 16GB
        use_4bit = True
        if vram_gb < 8:
            batch, accum, seq = 1, 16, min(512, preferred_max_seq)
            notes = "Low VRAM (<8GB): small batch, long accumulation, seq<=512."
        elif vram_gb < 16:
            batch, accum, seq = 1, 8, min(1024, preferred_max_seq)
            notes = "Mid VRAM (<16GB): 4-bit QLoRA enforced, seq<=1024."
        else:
            batch, accum, seq = 2, 4, preferred_max_seq
            notes = ">=16GB VRAM: slightly larger micro-batch."

        return HardwareProfile(
            device="cuda",
            gpu_name=gpu_name,
            vram_gb=round(vram_gb, 2),
            use_4bit=use_4bit,
            dtype="bfloat16" if bf16_ok else "float16",
            bf16=bf16_ok,
            fp16=not bf16_ok,
            per_device_train_batch_size=batch,
            per_device_eval_batch_size=1,
            gradient_accumulation_steps=accum,
            max_seq_length=seq,
            max_samples_cpu=2000,
            notes=notes,
        )

    # Apple Metal (optional)
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return HardwareProfile(
            device="mps",
            gpu_name="Apple MPS",
            vram_gb=0.0,
            use_4bit=False,  # bitsandbytes typically CUDA-only
            dtype="float16",
            bf16=False,
            fp16=True,
            per_device_train_batch_size=1,
            per_device_eval_batch_size=1,
            gradient_accumulation_steps=16,
            max_seq_length=min(512, preferred_max_seq),
            max_samples_cpu=1000,
            notes="MPS detected: 4-bit bitsandbytes unavailable; use smaller seq/data.",
        )

    return HardwareProfile(
        device="cpu",
        gpu_name=None,
        vram_gb=0.0,
        use_4bit=False,
        dtype="float32",
        bf16=False,
        fp16=False,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=1,
        max_seq_length=min(256, preferred_max_seq),
        max_samples_cpu=500,
        notes="CPU-only: use a tiny subset for pipeline smoke tests. Not for real training.",
    )


def ensure_dirs(*paths: str) -> None:
    for p in paths:
        os.makedirs(p, exist_ok=True)


def save_json(obj: Any, path: str) -> None:
    ensure_dirs(os.path.dirname(path) or ".")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=str)


def load_json(path: str) -> Any:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def setup_logging(log_dir: str, name: str = "medical_ft") -> logging.Logger:
    ensure_dirs(log_dir)
    log_path = os.path.join(log_dir, f"{name}.log")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(log_path, encoding="utf-8"),
        ],
        force=True,
    )
    log = logging.getLogger(name)
    log.info("Logging to %s", log_path)
    return log


def hardware_summary(hw: HardwareProfile) -> str:
    return (
        f"device={hw.device} gpu={hw.gpu_name} vram={hw.vram_gb}GB "
        f"dtype={hw.dtype} 4bit={hw.use_4bit} "
        f"batch={hw.per_device_train_batch_size} "
        f"accum={hw.gradient_accumulation_steps} "
        f"seq={hw.max_seq_length} | {hw.notes}"
    )


def dataclass_to_dict(obj: Any) -> dict:
    return asdict(obj)
