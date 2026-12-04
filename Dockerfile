FROM python:3.10-slim

# FFmpeg本体と、AMRエンコードに必要なライブラリをインストール
RUN apt-get update && apt-get install -y \
    ffmpeg \
    libopencore-amrnb0 \
    libopencore-amrwb0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

CMD uvicorn main:app --host 0.0.0.0 --port $PORT
