FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

COPY app_coins.py .
COPY templates ./templates
COPY weights/best.pt ./weights/best.pt

ENV OMP_NUM_THREADS=1
ENV YOLO_OFFLINE=true

CMD ["sh", "-c", "uvicorn app_coins:app --host 0.0.0.0 --port ${PORT:-8000}"]