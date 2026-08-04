# Stop training & use current checkpoint

Training is already stopped if Colab failed to connect. Use your **Drive** checkpoint.

## 1) Download from Google Drive (browser)

Open:

[Google Drive](https://drive.google.com) →  
`MyDrive` → `medical_finetuning_runs` → `qwen25_10k` → `checkpoints`

Download the **highest** folder, e.g.:

- `checkpoint-400` (or newer if present: 500, 600, …)

Put it here on your PC, for example:

`C:\Users\velur\Downloads\medical_finetuning\outputs\checkpoints\checkpoint-400`

## 2) Export clean adapters

```powershell
cd C:\Users\velur\Downloads\medical_finetuning
.\.venv\Scripts\Activate.ps1

python export_checkpoint_adapters.py `
  --checkpoint .\outputs\checkpoints\checkpoint-400 `
  --out .\outputs\adapters
```

## 3) Run Gradio with that checkpoint

**Note:** this PC has no GPU — HF 3B load will be **slow** on CPU.  
For a quick chat UI without the fine-tune weights, use Ollama instead.

### Fine-tuned (HF + adapter, slow on CPU)
```powershell
python app.py `
  --backend hf `
  --model_path unsloth/Qwen2.5-3B-Instruct `
  --adapter_path .\outputs\adapters `
  --no_4bit
```

### Fast local chat (base Ollama, not your fine-tune)
```powershell
python app.py --backend ollama
```

## Resume later on Colab
When Colab works again: open `colab_RESUME_train.ipynb` → new GPU → cells 1–5 → cell 7.
