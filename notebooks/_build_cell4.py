from pathlib import Path

b64 = Path("notebooks/_zip_b64.txt").read_text().strip()
cell = f'''# 4) Bootstrap project onto Colab disk (no Drive required)
import base64, zipfile, io, os
from pathlib import Path

ZIP_B64 = """{b64}"""

PROJECT = "/content/medical_finetuning"
Path(PROJECT).mkdir(parents=True, exist_ok=True)
raw = base64.b64decode(ZIP_B64)
with zipfile.ZipFile(io.BytesIO(raw)) as zf:
    zf.extractall(PROJECT)
os.chdir(PROJECT)
print("Working in", os.getcwd())
print("Files:", sorted(os.listdir(".")))
'''
Path("notebooks/_cell4_source.py").write_text(cell, encoding="utf-8")
print("wrote", len(cell), "chars")
