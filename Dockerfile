FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=5000 \
    CUDA_VISIBLE_DEVICES=-1 \
    TF_CPP_MIN_LOG_LEVEL=2

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py sentiment_engine.py test_inference.py ./
COPY templates/ ./templates/
COPY static/ ./static/
COPY Models/model_weights.npz Models/vocab.json ./Models/

RUN useradd --create-home --shell /bin/bash appuser \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 5000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\", 5000)}/health', timeout=3)" || exit 1

CMD ["sh", "-c", "gunicorn -w 1 --threads 2 --timeout 120 -b 0.0.0.0:${PORT:-5000} app:app"]
