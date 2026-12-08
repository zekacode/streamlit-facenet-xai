#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
if [ ! -d .venv ]; then
  python3 -m venv .venv
  .venv/bin/pip install --upgrade pip
  # Torch versi CPU (jauh lebih ringan; hapus baris ini bila ingin versi GPU/CUDA)
  .venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
  .venv/bin/pip install -r requirements.txt
fi
.venv/bin/streamlit run app.py
