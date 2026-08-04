# Medical LLaMA 3.2 QLoRA Fine-Tuning

Production-style pipeline to fine-tune a **local LLaMA 3.2** model on
[`ruslanmv/ai-medical-chatbot`](https://huggingface.co/datasets/ruslanmv/ai-medical-chatbot)
with **QLoRA**, evaluate it, plot validation loss, and serve a Gradio UI.

## Project layout

| File | Role |
|------|------|
| `config.py` | Defaults, system prompt, LoRA/train settings |
| `utils.py` | GPU/VRAM auto-detection, logging helpers |
| `data.py` | Load, clean, instruction-format, 80/10/10 splits |
| `train.py` | QLoRA + TRL `SFTTrainer` |
| `eval.py` | Val/test loss + before/after qualitative samples |
| `inference.py` | Generation + optional streaming |
| `app.py` | Gradio demo (portable local/cloud) |
| `plot_loss.py` | Re-plot loss from saved logs |
| `checkpoint.md` | Progress log for this project |

## Prerequisites

1. **Python** 3.10+ (3.12 OK)
2. **Local LLaMA 3.2 Instruct** weights (1B or 3B recommended), e.g.:
   - `./models/Llama-3.2-3B-Instruct`
   - or set env `LLAMA_MODEL_PATH`
3. **NVIDIA GPU + CUDA** strongly recommended for real training  
   - This machine currently had no `nvidia-smi` in PATH → training will fall back to a **tiny CPU subset** unless you use a CUDA machine.
4. Accept Meta’s Llama license on Hugging Face if you download the model from HF.

### Windows + bitsandbytes note

`bitsandbytes` 4-bit QLoRA is most reliable on **Linux + CUDA**. On Windows, prefer WSL2/Linux or a cloud GPU if 4-bit install fails.

## Install

```bash
cd medical_finetuning
python -m venv .venv

# Windows PowerShell
.\.venv\Scripts\Activate.ps1

# Linux / macOS
# source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt

# Install a CUDA build of torch that matches your driver if needed:
# https://pytorch.org/get-started/locally/
```

## Step-by-step runbook

### 1) Point to your local model

```powershell
$env:LLAMA_MODEL_PATH = "C:\path\to\Llama-3.2-3B-Instruct"
# or pass --model_path on every command
```

### 2) Inspect / preprocess dataset (optional smoke test)

```bash
python data.py
```

This loads `ruslanmv/ai-medical-chatbot`, auto-detects columns (typically `Patient`/`Doctor`), formats instruction text, and prints a sample.

### 3) Fine-tune with QLoRA

**Full dataset** (GPU required for a serious run):

```bash
python train.py --model_path "%LLAMA_MODEL_PATH%" --max_seq_length 1024 --num_train_epochs 2 --lora_r 16
```

**Merge LoRA into base** (optional, needs more RAM/VRAM):

```bash
python train.py --model_path "%LLAMA_MODEL_PATH%" --merge_adapters
```

Artifacts:

- LoRA adapters + tokenizer → `./outputs/adapters`
- Trainer checkpoints → `./outputs/medical-llama32-qlora`
- Logs / metrics → `./outputs/logs/`
- Loss plot → `./outputs/plots/val_loss.png`

CPU smoke test (auto-limited samples):

```bash
python train.py --model_path "%LLAMA_MODEL_PATH%" --max_samples 200 --num_train_epochs 1
```

### 4) Evaluate

```bash
python eval.py --model_path "%LLAMA_MODEL_PATH%" --adapter_path ./outputs/adapters
```

Results: `./outputs/logs/eval_results.json` (val/test loss, base vs fine-tuned probes, held-out examples).

### 5) Visualize validation loss

Training already writes `./outputs/plots/val_loss.png`. To re-plot:

```bash
python plot_loss.py --log_history ./outputs/logs/trainer_log_history.json --plot_path ./outputs/plots/val_loss.png
```

Open the PNG in any image viewer.

### 6) Deploy with Gradio (local or share link)

```bash
# Local
python app.py --model_path "%LLAMA_MODEL_PATH%" --adapter_path ./outputs/adapters

# Cloud-friendly public link
python app.py --model_path "%LLAMA_MODEL_PATH%" --adapter_path ./outputs/adapters --share --server_name 0.0.0.0
```

UI: medical query box, response box, temperature (0.3–0.7), max tokens, optional streaming.

## Instruction format

Samples are stored as:

```text
<|system|>
You are a helpful medical assistant. ... (disclaimer) ...
<|user|>
{patient question}
<|assistant|>
{doctor response}
```

Inference prefers the tokenizer’s native Llama 3.2 chat template when available, with the same medical system prompt.

## Hardware-aware defaults

| Detected | Behavior |
|----------|----------|
| CUDA &lt; 8GB | 4-bit QLoRA, batch 1, accum 16, seq ≤ 512 |
| CUDA &lt; 16GB | 4-bit QLoRA enforced, seq ≤ 1024 |
| CUDA ≥ 16GB | 4-bit QLoRA, slightly larger micro-batch |
| CPU | No 4-bit; ≤ ~500 samples for smoke tests |

## Safety

- System prompt always includes a medical disclaimer.
- Gradio shows a visible disclaimer.
- Decoding defaults: temperature ~0.5, capped max tokens.

## Scaling / improving performance

1. Prefer **Llama-3.2-3B-Instruct** over 1B for quality; use 1B if VRAM is tight.
2. Raise LoRA rank to **32** and train **3+ epochs** if val loss still dropping.
3. Filter dataset more aggressively (length, language ID, duplicate removal).
4. Use **packing** / longer context when VRAM allows (`max_seq_length=2048`).
5. Add `wandb` or TensorBoard (`report_to`) for richer monitoring.
6. Evaluate with medical QA benchmarks (e.g. MedQA-style held-out sets), not only loss.
7. For production serving: vLLM / TGI with merged or adapter-backed deployment.
8. Consider DPO/ORPO after SFT for safer, more cautious answers.

## Environment variables

| Variable | Meaning |
|----------|---------|
| `LLAMA_MODEL_PATH` | Default local model directory |
| `HF_TOKEN` | Hugging Face token (dataset/model download if gated) |
