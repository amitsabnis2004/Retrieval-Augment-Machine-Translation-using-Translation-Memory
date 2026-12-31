# The translation service on the CPU (SPEC-009). Models and data are not in the image:
# Compose mounts them from bundle/.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONHASHSEED=0 PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/bundle/hf-cache HF_HUB_OFFLINE=1 HF_MODULES_CACHE=/tmp/hf-modules \
    HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false

# OpenMP, needed by faiss and torch.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
RUN pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
COPY docker/requirements.txt docker/requirements.txt
RUN pip install -r docker/requirements.txt
COPY third_party/indictranstoolkit /tmp/indictranstoolkit
RUN pip install --no-deps /tmp/indictranstoolkit && rm -rf /tmp/indictranstoolkit

COPY src src
# The app reads data/tm_store and runs/ in its folder; both come from the bundle.
RUN useradd --create-home app && mkdir -p data/app bundle \
    && ln -s /app/bundle/tm_store data/tm_store && ln -s /app/bundle/runs runs \
    && chown app:app data/app
USER app

EXPOSE 8000
CMD ["python", "-m", "uvicorn", "src.app.main:app", "--host", "0.0.0.0", "--port", "8000"]
