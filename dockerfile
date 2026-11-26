FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    CODING_AGENT_ROOT=/app \
    ASSET_DOWNLOAD_PREFIX=/api/v1/agents/download

WORKDIR /app

# System dependencies for PyAudio/speech_recognition, httpx/SSL, and general media handling
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    portaudio19-dev \
    libasound2-dev \
    ffmpeg \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

RUN pip install --no-cache-dir --prefer-binary --default-timeout=120 --retries 5 -r requirements.txt

COPY . .

RUN mkdir -p /app/generated_assets

EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]