import os
import shutil
import subprocess
import tempfile
import uuid
from fastapi import FastAPI, File, Form, UploadFile, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

app = FastAPI(title="FFmpeg Standard Header Converter API")

# Lovableのフロントエンドからのアクセスを許可（CORS設定）
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://videoaudioconverte.lovable.app",
        "http://localhost:5173",
        "http://localhost:3000",
        "*"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["Content-Disposition"],
)

# 各フォーマットの業界標準ヘッダー・コーデック・MIMEタイプ設定
# - profile:v main / level 3.1 + yuv420p: iPhone/Android/PCすべてで再生可能なH.264標準仕様
# - ar 44100 -ac 2: スマホ・PC標準のサンプリングレートとチャンネル数
# - movflags +faststart: ヘッダー(moov atom)を先頭に配置して即座に再生可能にする
FORMAT_OPTIONS = {
    # --- 動画形式 ---
    "mp4": {
        "ext": "mp4",
        "mime": "video/mp4",
        "args": [
            "-f", "mp4",
            "-vcodec", "libx264", "-profile:v", "main", "-level", "3.1",
            "-pix_fmt", "yuv420p", "-preset", "veryfast", "-crf", "24",
            "-acodec", "aac", "-ar", "44100", "-ac", "2", "-b:a", "128k",
            "-movflags", "+faststart"
        ]
    },
    "m4v": {
        "ext": "m4v",
        "mime": "video/x-m4v",
        "args": [
            "-f", "ipod",
            "-vcodec", "libx264", "-profile:v", "main", "-level", "3.1",
            "-pix_fmt", "yuv420p", "-preset", "veryfast", "-crf", "24",
            "-acodec", "aac", "-ar", "44100", "-ac", "2", "-b:a", "128k",
            "-movflags", "+faststart"
        ]
    },
    "mov": {
        "ext": "mov",
        "mime": "video/quicktime",
        "args": [
            "-f", "mov",
            "-vcodec", "libx264", "-profile:v", "main", "-level", "3.1",
            "-pix_fmt", "yuv420p", "-preset", "veryfast", "-crf", "24",
            "-acodec", "aac", "-ar", "44100", "-ac", "2", "-b:a", "128k",
            "-movflags", "+faststart"
        ]
    },
    "avi": {
        "ext": "avi",
        "mime": "video/x-msvideo",
        # AVI標準は MPEG-4 Part 2 (Xvid互換) + MP3 音声（AACを入れると多くのプレイヤーで再生不可になるため）
        "args": [
            "-f", "avi",
            "-vcodec", "mpeg4", "-vtag", "XVID", "-q:v", "5",
            "-pix_fmt", "yuv420p",
            "-acodec", "libmp3lame", "-ar", "44100", "-ac", "2", "-b:a", "128k"
        ]
    },
    "mkv": {
        "ext": "mkv",
        "mime": "video/x-matroska",
        "args": [
            "-f", "matroska",
            "-vcodec", "libx264", "-profile:v", "main", "-level", "3.1",
            "-pix_fmt", "yuv420p", "-preset", "veryfast", "-crf", "24",
            "-acodec", "aac", "-ar", "44100", "-ac", "2", "-b:a", "128k"
        ]
    },
    "webm": {
        "ext": "webm",
        "mime": "video/webm",
        "args": [
            "-f", "webm",
            "-vcodec", "libvpx-vp9", "-pix_fmt", "yuv420p",
            "-deadline", "realtime", "-cpu-used", "4", "-crf", "32", "-b:v", "0",
            "-acodec", "libopus", "-ar", "48000", "-ac", "2", "-b:a", "128k"
        ]
    },
    "3gp": {
        "ext": "3gp",
        "mime": "video/3gpp",
        # 3GP標準仕様: H.263 (176x144 または 352x288) + AAC-LC
        "args": [
            "-f", "3gp",
            "-vcodec", "h263", "-s", "352x288", "-r", "15", "-b:v", "256k",
            "-acodec", "aac", "-ar", "16000", "-ac", "1", "-b:a", "32k"
        ]
    },
    "3g2": {
        "ext": "3g2",
        "mime": "video/3gpp2",
        "args": [
            "-f", "3g2",
            "-vcodec", "h263", "-s", "352x288", "-r", "15", "-b:v", "256k",
            "-acodec", "aac", "-ar", "16000", "-ac", "1", "-b:a", "32k"
        ]
    },
    "gif": {
        "ext": "gif",
        "mime": "image/gif",
        "args": [
            "-f", "gif",
            "-vf", "fps=10,scale=480:-1:flags=lanczos", "-loop", "0"
        ]
    },

    # --- 音声形式 ---
    "mp3": {
        "ext": "mp3",
        "mime": "audio/mpeg",
        # ID3v2.3ヘッダーを付与してWindows/Mac/スマホ全対応
        "args": [
            "-vn", "-f", "mp3",
            "-acodec", "libmp3lame", "-ar", "44100", "-ac", "2", "-b:a", "192k",
            "-id3v2_version", "3"
        ]
    },
    "wav": {
        "ext": "wav",
        "mime": "audio/wav",
        # 標準RIFF WAV (16bit PCM 44.1kHz ステレオ)
        "args": [
            "-vn", "-f", "wav",
            "-acodec", "pcm_s16le", "-ar", "44100", "-ac", "2"
        ]
    },
    "aac": {
        "ext": "aac",
        "mime": "audio/aac",
        # ADTSヘッダー付きAACストリーム
        "args": [
            "-vn", "-f", "adts",
            "-acodec", "aac", "-ar", "44100", "-ac", "2", "-b:a", "192k"
        ]
    },
    "ogg": {
        "ext": "ogg",
        "mime": "audio/ogg",
        "args": [
            "-vn", "-f", "ogg",
            "-acodec", "libvorbis", "-ar", "44100", "-ac", "2", "-q:a", "4"
        ]
    },
    "opus": {
        "ext": "opus",
        "mime": "audio/opus",
        # Oggコンテナに格納された標準Opusファイル
        "args": [
            "-vn", "-f", "opus",
            "-acodec", "libopus", "-ar", "48000", "-ac", "2", "-b:a", "128k"
        ]
    },
    "flac": {
        "ext": "flac",
        "mime": "audio/flac",
        "args": [
            "-vn", "-f", "flac",
            "-acodec", "flac", "-ar", "44100", "-ac", "2"
        ]
    },
    "aiff": {
        "ext": "aiff",
        "mime": "audio/aiff",
        # 標準AIFF (16bit Big-Endian PCM)
        "args": [
            "-vn", "-f", "aiff",
            "-acodec", "pcm_s16be", "-ar", "44100", "-ac", "2"
        ]
    },
    "ac3": {
        "ext": "ac3",
        "mime": "audio/ac3",
        "args": [
            "-vn", "-f", "ac3",
            "-acodec", "ac3", "-ar", "48000", "-ac", "2", "-b:a", "192k"
        ]
    },
    "eac3": {
        "ext": "eac3",
        "mime": "audio/eac3",
        "args": [
            "-vn", "-f", "eac3",
            "-acodec", "eac3", "-ar", "48000", "-ac", "2", "-b:a", "256k"
        ]
    },
    "raw": {
        "ext": "raw",
        "mime": "application/octet-stream",
        # ヘッダーなし生PCM (44.1kHz 16bit Little-Endian ステレオ)
        "args": [
            "-vn", "-f", "s16le",
            "-acodec", "pcm_s16le", "-ar", "44100", "-ac", "2"
        ]
    },
    "amr_nb": {
        "ext": "amr",
        "mime": "audio/amr",
        # AMR-NB標準ヘッダー (#!AMR\n) + 8000Hz モノラル
        "args": [
            "-vn", "-f", "amr",
            "-acodec", "libopencore_amrnb", "-ar", "8000", "-ac", "1", "-b:a", "12.2k"
        ]
    },
    "amr_wb": {
        "ext": "amr",
        "mime": "audio/amr-wb",
        # AMR-WB標準ヘッダー (#!AMR-WB\n) + 16000Hz モノラル
        "args": [
            "-vn", "-f", "amr",
            "-acodec", "libopencore_amrwb", "-ar", "16000", "-ac", "1", "-b:a", "23.85k"
        ]
    },
}

def cleanup_dir(dir_path: str):
    shutil.rmtree(dir_path, ignore_errors=True)

@app.get("/")
def health_check():
    return {"status": "ok", "message": "FFmpeg Standard Header Server is running"}

@app.post("/convert")
async def convert_media(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    format: str = Form(...)
):
    target_key = format.lower().strip().lstrip(".")
    if target_key not in FORMAT_OPTIONS:
        raise HTTPException(
            status_code=400,
            detail=f"未対応のフォーマットです: {format}"
        )

    spec = FORMAT_OPTIONS[target_key]
    out_ext = spec["ext"]
    mime_type = spec["mime"]
    ffmpeg_args = spec["args"]

    work_dir = tempfile.mkdtemp(prefix="ffmpeg_")
    input_filename = file.filename or f"input_{uuid.uuid4().hex}"
    input_path = os.path.join(work_dir, f"in_{input_filename}")
    base_name = os.path.splitext(input_filename)[0]
    output_filename = f"{base_name}.{out_ext}"
    output_path = os.path.join(work_dir, output_filename)

    try:
        with open(input_path, "wb") as buffer:
            while chunk := await file.read(1024 * 1024):
                buffer.write(chunk)

        # -map_metadata -1 で元ファイルの壊れたメタデータを破棄し、クリーンな標準ヘッダーのみを書き込む
        cmd = [
            "ffmpeg",
            "-y",
            "-threads", "1",
            "-i", input_path,
            "-map_metadata", "-1",
            *ffmpeg_args,
            "-threads", "1",
            output_path
        ]

        result = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=300
        )

        if result.returncode != 0 or not os.path.exists(output_path):
            cleanup_dir(work_dir)
            raise HTTPException(
                status_code=500,
                detail=f"FFmpeg変換エラー: {result.stderr[-500:]}"
            )

        background_tasks.add_task(cleanup_dir, work_dir)

        return FileResponse(
            path=output_path,
            filename=output_filename,
            media_type=mime_type
        )

    except HTTPException:
        raise
    except Exception as e:
        cleanup_dir(work_dir)
        raise HTTPException(status_code=500, detail=str(e))
