@echo off
cd /d %~dp0
if not exist .venv (
  python -m venv .venv
  .venv\Scripts\pip install --upgrade pip
  rem Torch versi CPU (jauh lebih ringan; hapus baris ini bila ingin versi GPU/CUDA)
  .venv\Scripts\pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
  .venv\Scripts\pip install -r requirements.txt
)
.venv\Scripts\streamlit run app.py
pause
