FROM python:3.12-slim
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 \
    YARDVIEW_MODEL_DIR=/opt/yardview-model HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_OFFLINE=1
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 ca-certificates && rm -rf /var/lib/apt/lists/*
COPY requirements.txt requirements-hosted.txt ./
RUN pip install torch==2.7.1 torchvision==0.22.1 --index-url "$TORCH_INDEX" && pip install -r requirements-hosted.txt
COPY scripts/fetch_model.py scripts/fetch_model.py
RUN HF_HUB_OFFLINE=0 python scripts/fetch_model.py --output /opt/yardview-model
RUN useradd --create-home --uid 10001 yardview && chown -R yardview:yardview /opt/yardview-model
COPY app.py detector.py volume.py wsgi.py ./
COPY static static
USER yardview
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=3)"
CMD ["gunicorn", "--bind", "0.0.0.0:8000", "--workers", "1", "--threads", "4", "--timeout", "900", "--graceful-timeout", "900", "wsgi:application"]
