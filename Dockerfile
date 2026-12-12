FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/PhishEye:/app

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --system phisheye \
    && useradd --system --gid phisheye --create-home phisheye

COPY PhishEye/requirements.txt /app/PhishEye/requirements.txt
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r /app/PhishEye/requirements.txt

COPY --chown=phisheye:phisheye PhishEye/ /app/PhishEye/
COPY --chown=phisheye:phisheye README.md /app/README.md

USER phisheye

EXPOSE 8501 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -fsS http://localhost:8501/_stcore/health || exit 1

CMD ["streamlit", "run", "PhishEye/App.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true"]
