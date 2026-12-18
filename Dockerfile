FROM python:3.11-slim

ENV DEBIAN_FRONTEND=noninteractive
WORKDIR /app

# ビルドツールとAMR関連パッケージをインストール
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    pkg-config \
    ca-certificates \
    curl \
    xz-utils \
    yasm \
    nasm \
    libopencore-amrnb-dev \
    libopencore-amrwb-dev \
    && rm -rf /var/lib/apt/lists/*

# VisualOn AMR-WB エンコーダー (vo-amrwbenc) をソースからビルド＆インストール
ARG VO_AMRWBENC_VERSION=0.1.3
RUN curl -fsSL "https://downloads.sourceforge.net/project/opencore-amr/vo-amrwbenc/vo-amrwbenc-${VO_AMRWBENC_VERSION}.tar.gz" -o /tmp/vo-amrwbenc.tar.gz \
    && tar -xf /tmp/vo-amrwbenc.tar.gz -C /tmp \
    && cd "/tmp/vo-amrwbenc-${VO_AMRWBENC_VERSION}" \
    && ./configure --prefix=/usr/local --disable-shared --enable-static \
    && make -j2 \
    && make install \
    && ldconfig \
    && rm -rf /tmp/vo-amrwbenc.tar.gz "/tmp/vo-amrwbenc-${VO_AMRWBENC_VERSION}"

# FFmpeg を AMR-NB / AMR-WB 有効でビルド
ARG FFMPEG_VERSION=7.1
RUN curl -fsSL "https://ffmpeg.org/releases/ffmpeg-${FFMPEG_VERSION}.tar.xz" -o /tmp/ffmpeg.tar.xz \
    && tar -xf /tmp/ffmpeg.tar.xz -C /tmp \
    && cd "/tmp/ffmpeg-${FFMPEG_VERSION}" \
    && PKG_CONFIG_PATH="/usr/local/lib/pkgconfig:${PKG_CONFIG_PATH}" \
       ./configure \
        --prefix=/usr/local \
        --enable-gpl \
        --enable-version3 \
        --enable-libopencore-amrnb \
        --enable-libopencore-amrwb \
        --enable-libvo-amrwbenc \
    && make -j2 \
    && make install \
    && ldconfig \
    && rm -rf /tmp/ffmpeg.tar.xz "/tmp/ffmpeg-${FFMPEG_VERSION}"

# 組み込まれたAMR系エンコーダーの確認
RUN ffmpeg -hide_banner -encoders | grep -i amr || true

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port ${PORT:-8000}"]
