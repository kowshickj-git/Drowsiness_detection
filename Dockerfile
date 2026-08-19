FROM python:3.12-slim

WORKDIR /app

# libgl1 / libglib2.0-0 are needed by opencv-python-headless at import time
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

COPY main.py api.py ./

EXPOSE 8000

# Render (and most PaaS) inject $PORT; default to 8000 for local docker run.
CMD uvicorn api:app --host 0.0.0.0 --port ${PORT:-8000}
