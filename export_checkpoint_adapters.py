"""Export a clean LoRA adapter folder from a HF Trainer checkpoint-* directory."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path


ADAPTER_FILES = {
    "adapter_config.json",
    "adapter_model.safetensors",
    "adapter_model.bin",
    "adapter_model.safetensors.index.json",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Copy LoRA files out of a checkpoint-* folder")
    p.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to checkpoint-400 (or latest) folder from Drive",
    )
    p.add_argument(
        "--out",
        type=str,
        default="./outputs/adapters",
        help="Destination adapter directory",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    src = Path(args.checkpoint)
    dst = Path(args.out)
    if not src.is_dir():
        raise SystemExit(f"Checkpoint not found: {src}")

    dst.mkdir(parents=True, exist_ok=True)
    copied = []

    # Preferred: PEFT adapter files sitting in the checkpoint root
    for name in ADAPTER_FILES:
        f = src / name
        if f.exists() and f.is_file():
            shutil.copy2(f, dst / name)
            copied.append(name)

    # Tokenizer files if present (optional but useful)
    for name in (
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "vocab.json",
        "merges.txt",
        "added_tokens.json",
        "chat_template.jinja",
    ):
        f = src / name
        if f.exists() and f.is_file():
            shutil.copy2(f, dst / name)
            copied.append(name)

    if not any(
        (dst / n).exists()
        for n in ("adapter_config.json", "adapter_model.safetensors", "adapter_model.bin")
    ):
        # Fallback: sometimes files are nested
        found = list(src.rglob("adapter_config.json"))
        if not found:
            raise SystemExit(
                f"No LoRA adapter files in {src}. "
                "Open the folder and confirm adapter_config.json exists."
            )
        nest = found[0].parent
        for f in nest.iterdir():
            if f.is_file() and (
                f.name.startswith("adapter_")
                or f.name in ADAPTER_FILES
                or "tokenizer" in f.name
                or f.name in {"vocab.json", "merges.txt", "special_tokens_map.json"}
            ):
                shutil.copy2(f, dst / f.name)
                copied.append(f.name)

    print("Exported adapters to", dst.resolve())
    print("Files:", sorted({p.name for p in dst.iterdir() if p.is_file()}))
    print(
        "\nRun Gradio:\n"
        f'  python app.py --backend hf --model_path unsloth/Qwen2.5-3B-Instruct '
        f'--adapter_path "{dst}"'
    )


if __name__ == "__main__":
    main()
