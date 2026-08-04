# Rebuild Colab notebook with Drive save + restore/resume cells
import base64
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks" / "colab_qlora_train.ipynb"
ZIP_PATH = ROOT / "notebooks" / "medical_finetuning_colab.zip"

FILES = [
    "config.py",
    "data.py",
    "utils.py",
    "train.py",
    "eval.py",
    "inference.py",
    "app.py",
    "plot_loss.py",
    "ollama_client.py",
    "requirements.txt",
]

with zipfile.ZipFile(ZIP_PATH, "w", zipfile.ZIP_DEFLATED) as zf:
    for name in FILES:
        zf.write(ROOT / name, arcname=name)

b64 = base64.b64encode(ZIP_PATH.read_bytes()).decode()


def as_source(text: str):
    lines = text.splitlines(keepends=True)
    if lines and not lines[-1].endswith("\n"):
        lines[-1] += "\n"
    return lines


md0 = """# Medical QLoRA Fine-Tune (Colab) + checkpoint restore

**Model:** `unsloth/Qwen2.5-3B-Instruct`  
**Data:** 10k → 80/10/10  
**Checkpoints (durable):** `MyDrive/medical_finetuning_runs/qwen25_10k/`

### Stop / resume workflow
1. Train until you see `checkpoint-200` (or later) under Drive `checkpoints/`
2. You may stop the kernel / runtime
3. Later: reconnect **GPU** → run cells **1 → 5** (setup) → run **cell 6 (rescue if needed)** → **cell 7 (train)**  
4. Training **auto-resumes** from the latest `checkpoint-*` on Drive

Do **not** rely on cell download alone for resume — Drive is the source of truth.
"""

cell1 = """# 1) Check GPU
!nvidia-smi
import torch
assert torch.cuda.is_available(), 'Select a Colab GPU runtime (T4)'
print('CUDA OK:', torch.cuda.get_device_name(0),
      'VRAM GB:', round(torch.cuda.get_device_properties(0).total_memory/1024**3, 1))
"""

cell2 = """# 2) Install training stack (CUDA)
%pip install -q -U transformers datasets accelerate peft trl bitsandbytes sentencepiece matplotlib huggingface_hub
"""

cell3 = """# 3) Login to Hugging Face (paste token in the prompt — do not hardcode)
from huggingface_hub import login
login()
"""

cell4 = f'''# 4) Bootstrap project code onto Colab + mount Google Drive
import base64, zipfile, io, os, shutil
from pathlib import Path

ZIP_B64 = """{b64}"""

PROJECT = "/content/medical_finetuning"
Path(PROJECT).mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(io.BytesIO(base64.b64decode(ZIP_B64))) as zf:
    zf.extractall(PROJECT)
os.chdir(PROJECT)
print("Code ready in", PROJECT)

from google.colab import drive
drive.mount("/content/drive")

DRIVE_RUN = "/content/drive/MyDrive/medical_finetuning_runs/qwen25_10k"
for sub in ["checkpoints", "adapters", "logs", "plots"]:
    Path(DRIVE_RUN, sub).mkdir(parents=True, exist_ok=True)

os.environ["FT_PROJECT"] = PROJECT
os.environ["FT_DRIVE_RUN"] = DRIVE_RUN
os.environ["FT_OUTPUT_DIR"] = DRIVE_RUN + "/checkpoints"
os.environ["FT_ADAPTER_DIR"] = DRIVE_RUN + "/adapters"
os.environ["FT_LOG_DIR"] = DRIVE_RUN + "/logs"
os.environ["FT_PLOT_PATH"] = DRIVE_RUN + "/plots/val_loss.png"

print("Drive run dir:", DRIVE_RUN)
ckpts = sorted(Path(os.environ["FT_OUTPUT_DIR"]).glob("checkpoint-*"))
print("Drive checkpoints:", [p.name for p in ckpts] or "none yet")
'''

cell5 = """# 5) Helper: list Drive checkpoints + show resume target
from pathlib import Path
import os

out = Path(os.environ["FT_OUTPUT_DIR"])
ckpts = sorted(out.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
print("output_dir:", out)
if not ckpts:
    print("No checkpoints yet — next train run starts fresh.")
else:
    print("Found:")
    for p in ckpts:
        print(" ", p.name)
    print("Will auto-resume from:", ckpts[-1].name)
"""

cell6 = """# 6) RESCUE: copy local Colab checkpoints -> Google Drive
# Use this if you trained earlier into /content/.../outputs (NOT Drive).
# Safe to re-run. Existing Drive checkpoint-* folders are kept / updated.

import os, shutil
from pathlib import Path

drive_ckpt = Path(os.environ["FT_OUTPUT_DIR"])
drive_adp = Path(os.environ["FT_ADAPTER_DIR"])
drive_logs = Path(os.environ["FT_LOG_DIR"])
drive_ckpt.mkdir(parents=True, exist_ok=True)

# Common local places from the earlier non-Drive run
candidates = [
    Path("/content/medical_finetuning/outputs/medical-qwen25-qlora"),
    Path("/content/medical_finetuning/outputs"),
]

copied = []
for root in candidates:
    if not root.exists():
        continue
    # copy checkpoint-* dirs
    for ckpt in root.rglob("checkpoint-*"):
        if not ckpt.is_dir():
            continue
        dest = drive_ckpt / ckpt.name
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(ckpt, dest)
        copied.append(str(dest))
    # copy adapters if present
    for adp in root.rglob("adapter_config.json"):
        src = adp.parent
        for item in src.iterdir():
            target = drive_adp / item.name
            if item.is_file():
                shutil.copy2(item, target)
            elif item.is_dir() and item.name != "checkpoint-*":
                if target.exists():
                    shutil.rmtree(target)
                shutil.copytree(item, target)
        copied.append(f"adapters from {src}")
    # copy logs
    log_src = Path("/content/medical_finetuning/outputs/logs")
    if log_src.exists():
        for f in log_src.glob("*"):
            if f.is_file():
                shutil.copy2(f, drive_logs / f.name)
                copied.append(str(drive_logs / f.name))

print("Rescued items:" if copied else "Nothing local to rescue (OK if you already train to Drive).")
for c in copied:
    print(" -", c)

ckpts = sorted(drive_ckpt.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
print("Drive checkpoints now:", [p.name for p in ckpts] or "none")
"""

cell7 = """# 7) Train / RESUME on Drive (10k) — auto-resume from latest checkpoint-*
# If kernel dies: reconnect GPU → cells 1-5 → (optional 6) → run THIS cell again.

import os
from pathlib import Path

assert Path("/content/medical_finetuning/train.py").exists(), "Run cell 4 first"
assert os.environ.get("FT_OUTPUT_DIR"), "Run cell 4 first"

%cd /content/medical_finetuning

out = os.environ["FT_OUTPUT_DIR"]
adp = os.environ["FT_ADAPTER_DIR"]
log = os.environ["FT_LOG_DIR"]
plot = os.environ["FT_PLOT_PATH"]

ckpts = sorted(Path(out).glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
print("Starting train. Resume from:", ckpts[-1].name if ckpts else "NONE (fresh)")

!python train.py \
  --model_path unsloth/Qwen2.5-3B-Instruct \
  --max_samples 10000 \
  --max_seq_length 1024 \
  --num_train_epochs 2 \
  --lora_r 16 \
  --save_steps 100 \
  --resume_from_checkpoint auto \
  --output_dir {out} \
  --adapter_dir {adp} \
  --log_dir {log} \
  --plot_path {plot}
"""

cell8 = """# 8) Plot + download zip (adapters + checkpoints + logs)
from IPython.display import Image, display
import os
from pathlib import Path

plot = os.environ.get("FT_PLOT_PATH", "")
if plot and Path(plot).exists():
    display(Image(filename=plot))
else:
    print("Plot not ready yet:", plot)

out = os.environ["FT_OUTPUT_DIR"]
adp = os.environ["FT_ADAPTER_DIR"]
log = os.environ["FT_LOG_DIR"]

!zip -r /content/adapters_qwen_medical.zip {adp} {out} {log} {plot}
from google.colab import files
files.download("/content/adapters_qwen_medical.zip")
print("Also on Drive:", os.environ.get("FT_DRIVE_RUN"))
"""

md_end = """### Restore cheat-sheet
- **After disconnect:** GPU → cells 1–5 → cell 6 (only if local `/content` still has old checkpoints) → **cell 7**
- **Fresh machine / new runtime:** cells 1–5 → **cell 7** (Drive already has `checkpoint-*`)
- **Cell 8** is optional download to your PC; Drive already keeps progress
"""

cells = [
    {"cell_type": "markdown", "metadata": {}, "source": as_source(md0)},
    {"cell_type": "code", "metadata": {}, "source": as_source(cell1), "outputs": [], "execution_count": None},
    {"cell_type": "code", "metadata": {}, "source": as_source(cell2), "outputs": [], "execution_count": None},
    {"cell_type": "code", "metadata": {}, "source": as_source(cell3), "outputs": [], "execution_count": None},
    {"cell_type": "code", "metadata": {}, "source": as_source(cell4), "outputs": [], "execution_count": None},
    {"cell_type": "code", "metadata": {}, "source": as_source(cell5), "outputs": [], "execution_count": None},
    {"cell_type": "code", "metadata": {}, "source": as_source(cell6), "outputs": [], "execution_count": None},
    {"cell_type": "code", "metadata": {}, "source": as_source(cell7), "outputs": [], "execution_count": None},
    {"cell_type": "code", "metadata": {}, "source": as_source(cell8), "outputs": [], "execution_count": None},
    {"cell_type": "markdown", "metadata": {}, "source": as_source(md_end)},
]

nb = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
        "accelerator": "GPU",
    },
    "cells": cells,
}

NB.write_text(json.dumps(nb, indent=2, ensure_ascii=False), encoding="utf-8")
print("Wrote", NB, "cells", len(cells), "zip", ZIP_PATH.stat().st_size)
