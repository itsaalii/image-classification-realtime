# ==============================================================================
# Stage 1: Build Frontend React 19 + Vite + Tailwind CSS
# ==============================================================================
FROM node:22-alpine AS frontend-builder

WORKDIR /app/frontend

COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci

COPY frontend/ ./
RUN npm run build

# ==============================================================================
# Stage 2: Runtime Python 3.13 + Flask + Gunicorn (ML + ViT-Small DL + YOLO Gate)
# ==============================================================================
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOST=0.0.0.0 \
    PORT=5000 \
    OPEN_BROWSER=0 \
    OMP_NUM_THREADS=2 \
    OPENBLAS_NUM_THREADS=2 \
    YOLO_CONFIG_DIR=/tmp/Ultralytics \
    MPLCONFIGDIR=/tmp/matplotlib \
    TORCH_HOME=/tmp/torch \
    HF_HOME=/tmp/huggingface

# Library sistem minimal untuk OpenCV, PyTorch/YOLO, dan scikit-learn (OpenMP)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Pasang PyTorch CPU wheels terlebih dahulu agar image lebih ringkas (tanpa CUDA)
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
    "torch>=2.4.0" "torchvision>=0.19.0"

COPY requirements.docker.txt ./
RUN pip install --no-cache-dir -r requirements.docker.txt

# Salin kode aplikasi, bobot model ML + DL + YOLO, audio alert, dan hasil build frontend
COPY app_upload_modern.py feature_extractor.py dl_model_utils.py human_presence_gate.py ./
COPY model_terbaik_penataan_sepatu.pkl model_dl_terbaik_penataan_sepatu.pt yolo11n.pt ./
COPY ["ElevenLabs_2026-11-30T16_04_28_Mona - Storyteller_pvc_s50_sim75_v4.mp3", "./"]
COPY --from=frontend-builder /app/frontend/dist ./frontend/dist

RUN useradd --create-home --shell /bin/bash appuser \
    && mkdir -p /tmp/Ultralytics /tmp/matplotlib /tmp/torch /tmp/huggingface \
    && chown -R appuser:appuser /app /tmp/Ultralytics /tmp/matplotlib /tmp/torch /tmp/huggingface

USER appuser

EXPOSE 5000

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:5000/api/health', timeout=3)" || exit 1

# Gunakan 1 worker + multi-thread agar state HumanExitGate (_human_gates) tetap konsisten antar request
CMD ["gunicorn", "--bind", "0.0.0.0:5000", "--workers", "1", "--threads", "4", "--timeout", "120", "app_upload_modern:app"]
