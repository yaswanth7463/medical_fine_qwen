# Google Colab (no local GPU)

Use this when your PC has no NVIDIA GPU. Train on Colab's free **T4**, then download LoRA adapters back to this project.

## Steps

1. Open [Google Colab](https://colab.research.google.com/)
2. Upload `notebooks/colab_qlora_train.ipynb` (**File → Upload notebook**)
3. **Runtime → Change runtime type → T4 GPU**
4. Copy this whole `medical_finetuning` folder to Google Drive as:
   `MyDrive/medical_finetuning`
5. Run cells in order
6. When asked, paste your HF token into the login prompt (not into this repo)
7. Wait for training; download `adapters_qwen_medical.zip`

## Stop / restore workflow (notebook cells)

| Cell | Purpose |
|------|---------|
| 1–3 | GPU, install, HF login |
| 4 | Unpack code + **mount Drive** |
| 5 | List Drive checkpoints |
| 6 | **RESCUE** copy local `/content` checkpoints → Drive |
| 7 | **Train / resume** (`--resume_from_checkpoint auto`, saves every 100 steps on Drive) |
| 8 | Optional zip download |

If you disconnect: reconnect GPU → run 1–5 → run 6 only if needed → run **7**.



| Samples | Split | Free T4 (approx.) |
|--------:|-------|-------------------|
| 10,000 | ~8k/1k/1k | **2–5 hours** |
| 20,000 | ~16k/2k/2k | **3–8 hours** |

Colab free sessions can disconnect. Prefer saving to Drive (`USE_DRIVE=True`) so checkpoints persist.

## Shorter first run

In the train cell, change `--max_samples 20000` → `10000`.

## After training

Unzip adapters into `./outputs/adapters` on your PC. Your local CPU can still run Gradio slowly with HF, or keep using Ollama for chat and Colab only for fine-tuning.

## Stop the local CPU smoke job (optional)

If `train.py` is still running on this PC with 500 samples, end it in Task Manager / terminal (`Ctrl+C`) — it will not produce a useful 10k/20k model.
