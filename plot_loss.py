"""Re-plot validation/training loss from saved trainer logs."""

from __future__ import annotations

import argparse
import json
import os


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Plot training/validation loss curves")
    p.add_argument(
        "--log_history",
        type=str,
        default="./outputs/logs/trainer_log_history.json",
    )
    p.add_argument("--plot_path", type=str, default="./outputs/plots/val_loss.png")
    return p.parse_args()


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    args = parse_args()
    with open(args.log_history, encoding="utf-8") as f:
        history = json.load(f)

    train_steps, train_loss = [], []
    eval_steps, eval_loss = [], []
    for row in history:
        if "loss" in row and "eval_loss" not in row:
            train_steps.append(row.get("step", len(train_steps)))
            train_loss.append(row["loss"])
        if "eval_loss" in row:
            eval_steps.append(row.get("step", len(eval_steps)))
            eval_loss.append(row["eval_loss"])

    os.makedirs(os.path.dirname(args.plot_path) or ".", exist_ok=True)
    plt.figure(figsize=(9, 5))
    if train_loss:
        plt.plot(train_steps, train_loss, label="train_loss", alpha=0.85)
    if eval_loss:
        plt.plot(eval_steps, eval_loss, label="eval_loss / val_loss", marker="o")
    plt.xlabel("Training step")
    plt.ylabel("Loss")
    plt.title("Training / Validation Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(args.plot_path, dpi=150)
    print(f"Saved plot to {args.plot_path}")
    if not eval_loss:
        print("Note: no eval_loss entries found yet — train longer or lower --eval_steps.")


if __name__ == "__main__":
    main()
