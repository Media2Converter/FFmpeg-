import os
import shutil
import subprocess
import tempfile
import uuid
from fastapi import FastAPI, File, Form, UploadFile, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

app = FastAPI(title="FFmpeg Converter API")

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
)

# 画像のメニューにある全フォーマット＋基本形式に対応（Render 512MB RAM向け省メモリ設定）
FORMAT_OPTIONS = {
    # --- 動画形式 ---
    "mp4":  {"ext": "mp4",  "args": ["-vcodec", "libx264", "-preset", "veryfast", "-crf", "26", "-acodec", "aac", "-b:a", "128k"]},
    "m4v":  {"ext": "m4v",  "args": ["-vcodec", "libx264", "-preset", "veryfast", "-crf", "26", "-acodec", "aac", "-b:a", "128k"]},
    "mov":  {"ext": "mov",  "args": ["-vcodec", "libx264", "-preset", "veryfast", "-crf", "26", "-acodec", "aac", "-b:a", "128k"]},
    "avi":  {"ext": "avi",  "args": ["-vcodec", "libx264", "-preset", "veryfast", "-crf", "26", "-acodec", "aac", "-b:a", "128k"]},
    "mkv":  {"ext": "mkv",  "args": ["-vcodec", "libx264", "-preset", "veryfast", "-crf", "26", "-acodec", "aac", "-b:a", "128k"]},
    "webm": {"ext": "webm", "args": ["-vcodec", "libvpx-vp9", "-deadline", "realtime", "-cpu-used", "4", "-crf", "32", "-b:v", "0", "-acodec", "libopus"]},
    "3gp":  {"ext": "3gp",  "args": ["-vcodec", "h263", "-s", "352x288", "-r", "15", "-acodec", "aac", "-ar", "16000", "-ac", "1", "-b:a", "32k"]},
    "3g2":  {"ext": "3g2",  "args": ["-vcodec", "h263", "-s", "352x288", "-r", "15", "-acodec", "aac", "-ar", "16000", "-ac", "1", "-b:a", "32k"]},
    "gif":  {"ext": "gif",  "args": ["-vf", "fps=10,scale=480:-1:flags=lanczos", "-loop", "0"]},

    # --- 音声形式 ---
    "mp3":    {"ext": "mp3",  "args": ["-vn", "-acodec", "libmp3lame", "-q:a", "2"]},
    "wav":    {"ext": "wav",  "args": ["-vn", "-acodec", "pcm_s16le"]},
    "aac":    {"ext": "aac",  "args": ["-vn", "-acodec", "aac", "-b:a", "192k"]},
    "ogg":    {"ext": "ogg",  "args": ["-vn", "-acodec", "libvorbis", "-q:a", "4"]},
    "opus":   {"ext": "opus", "args": ["-vn", "-acodec", "libopus", "-b:a", "128k"]},
    "flac":   {"ext": "flac", "args": ["-vn", "-acodec", "flac"]},
    "aiff":   {"ext": "aiff", "args": ["-vn", "-acodec", "pcm_s16be"]},
    "ac3":    {"ext": "ac3",  "args": ["-vn", "-acodec", "ac3", "-b:a", "192k"]},
    "eac3":   {"ext": "eac3", "args": ["-vn", "-acodec", "eac3", "-b:a", "256k"]},
    "raw":    {"ext": "raw",  "args": ["-vn", "-f", "s16le", "-acodec", "pcm_s16le"]},
    "amr_nb": {"ext": "amr",  "args": ["-vn", "-acodec", "libopencore_amrnb", "-ar", "8000", "-ac", "1", "-b:a", "12.2k"]},
    "amr_wb": {"ext": "amr",  "args": ["-vn", "-acodec", "libopencore_amrwb", "-ar", "16000", "-ac", "1", "-b:a", "23.85k"]},
}

def cleanup_dir(dir_path: str):
    shutil.rmtree(dir_path, ignore_errors=True)

@app.get("/")
def health_check():
    return {"status": "ok", "message": "FFmpeg server is running"}

@app.post("/convert")
async def convert_media(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    format: str = Form(...)
):
    # 大文字・小文字や前後の空白・ドットを正規化（例: "AMR_NB" -> "amr_nb"）
    target_key = format.lower().strip().lstrip(".")
    if target_key not in FORMAT_OPTIONS:
        raise HTTPException(
            status_code=400,
            detail=f"未対応のフォーマットです: {format} (対応: {', '.join(FORMAT_OPTIONS.keys())})"
        )

    spec = FORMAT_OPTIONS[target_key]
    out_ext = spec["ext"]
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

        cmd = [
            "ffmpeg",
            "-y",
            "-threads", "1",
            "-i", input_path,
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
            media_type="application/octet-stream"
        )

    except HTTPException:
        raise
    except Exception as e:
        cleanup_dir(work_dir)
        raise HTTPException(status_code=500, detail=str(e))
