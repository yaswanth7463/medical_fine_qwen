# Checkpoint — Medical LLaMA 3.2 Fine-Tuning

Track what’s done, what’s pending, and key decisions. Update this file as you run steps.

---

## Status overview

| Area | Status | Notes |
|------|--------|--------|
| Project scaffolding | **Done** | Modular package in `medical_finetuning/` |
| Dataset pipeline (`data.py`) | **Done** | Schema auto-detect, clean, 80/10/10, instruction format |
| QLoRA train (`train.py`) | **Done** | TRL SFTTrainer, 4-bit, LoRA r=16, loss plot |
| Evaluation (`eval.py`) | **Done** | Val/test loss + base vs FT qualitative probes |
| Inference (`inference.py`) | **Done** | Controlled decoding + streaming |
| Gradio app (`app.py`) | **Done** | Query/response + temp/max-token sliders |
| Docs / requirements | **Done** | `README.md`, `requirements.txt` |
| Dependency install | **Pending** | Run `pip install -r requirements.txt` on training machine |
| Local model path configured | **Pending** | User has LLaMA 3.2 locally — set `--model_path` or `LLAMA_MODEL_PATH` |
| GPU / CUDA verified | **Pending** | Host check: `nvidia-smi` not found in this environment |
| Full dataset training run | **Pending** | Needs CUDA GPU for practical full-data QLoRA |
| Eval after training | **Pending** | Run `python eval.py` after adapters exist |
| Gradio smoke test | **Pending** | Run `python app.py` after training (or with base model) |

---

## Clarifications recorded (2026-08-03)

- **Hardware:** auto-detect (unknown VRAM) → safe QLoRA defaults in `utils.detect_hardware()`
- **Max sequence length:** **1024** (preferred)
- **Deployment:** portable **local + cloud** (`--share` / `0.0.0.0`)
- **Dataset size:** **20,000** samples, then **80/10/10** split (~16k / 2k / 2k)
- **Default model:** `unsloth/Qwen2.5-3B-Instruct` (HF). Llama 3.2 still works via `--model_path`
- **HF token:** set `HF_TOKEN` in environment or `.env` — **never paste into chat**

---

## What was implemented

### Files created

1. `config.py` — system prompt (medical disclaimer), LoRA/train/gen defaults  
2. `utils.py` — CUDA/MPS/CPU detection, VRAM-based batch/seq recommendations  
3. `data.py` — `ruslanmv/ai-medical-chatbot` load + preprocess + splits  
4. `train.py` — QLoRA + `SFTTrainer`, save adapters/tokenizer, optional merge, loss plot  
5. `eval.py` — quantitative loss + qualitative before/after samples  
6. `inference.py` — `MedicalAssistant`, generate + stream  
7. `app.py` — Gradio UI  
8. `plot_loss.py` — re-plot from `trainer_log_history.json`  
9. `requirements.txt`  
10. `README.md` — install + runbook + scaling tips  
11. `checkpoint.md` — this file  

### Dataset formatting

Instruction text saved as:

```text
<|system|>
{disclaimer medical assistant system prompt}
<|user|>
{input}
<|assistant|>
{output}
```

Inference uses Llama chat template when the tokenizer supports it.

### Training defaults

- QLoRA 4-bit NF4 + double quant (CUDA)
- LoRA `r=16`, `alpha=32`, `dropout=0.05`
- LR `2e-4`, epochs `2`, gradient checkpointing, mixed precision when available
- Eval/save during training; best checkpoint by `eval_loss`
- Plot: `./outputs/plots/val_loss.png`

---

## Your next actions (checklist)

- [ ] Place or link LLaMA 3.2 Instruct under a path and set `LLAMA_MODEL_PATH`
- [ ] Create venv and `pip install -r requirements.txt` (+ matching CUDA torch)
- [ ] Confirm GPU: `nvidia-smi` and `python -c "import torch; print(torch.cuda.is_available())"`
- [ ] Smoke test data: `python data.py`
- [ ] Train: `python train.py --model_path <YOUR_PATH> --max_seq_length 1024`
- [ ] Inspect plot: `./outputs/plots/val_loss.png` or `python plot_loss.py`
- [ ] Evaluate: `python eval.py --model_path <YOUR_PATH> --adapter_path ./outputs/adapters`
- [ ] Launch UI: `python app.py --model_path <YOUR_PATH> --adapter_path ./outputs/adapters`

---

## Run log (append entries below)

### 2026-08-03 — Initial scaffold

- Built complete modular pipeline as requested.
- Environment note: **Python 3.12.3** available; **no nvidia-smi** detected on the Cursor host → treat this host as CPU for training tests unless GPU drivers become visible.
- Awaiting user local model path + first training run.

### 2026-08-03 — Start training attempt (Qwen + 20k)

- Moved HF token from `.env.example` → `.env` (example file sanitized)
- HF auth OK (`yaswanth7463`)
- Host: **CPU only** — trainer auto-capped to **500** samples (not full 20k)
- Model download of `unsloth/Qwen2.5-3B-Instruct` completed; LoRA trainable params ready
- Train job running in background (`outputs/logs/train_console.log`)

### 2026-08-03 — Restore cells in notebook

- Notebook now has Drive mount, checkpoint list, RESCUE (local→Drive), train with `--resume_from_checkpoint auto`, download zip
- Reload `colab_qlora_train.ipynb` before using

### YYYY-MM-DD — (next)

- Train command used:
- Model path:
- Epochs / final train loss / final eval loss:
- Adapter path:
- Issues:

---

## Known risks / follow-ups

1. **Windows bitsandbytes** can be fragile — prefer Linux/WSL2/cloud GPU for QLoRA.  
2. TRL `SFTConfig` APIs evolve (`max_length` vs older `max_seq_length`); pin versions via `requirements.txt` if you hit arg errors.  
3. Full `ruslanmv/ai-medical-chatbot` is large — first epoch may take many hours on consumer GPUs.  
4. Always keep the medical disclaimer; do not present this as a clinical product.
