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
        "*"  # プレビューURL等からも繋がるように全許可（本番固定時は上記URLのみ推奨）
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 許可する出力フォーマットとFFmpegオプション（Render 512MB RAM向けに省メモリ設定）
FORMAT_OPTIONS = {
    "mp3": ["-vn", "-acodec", "libmp3lame", "-q:a", "2"],
    "wav": ["-vn", "-acodec", "pcm_s16le"],
    "aac": ["-vn", "-acodec", "aac", "-b:a", "192k"],
    "ogg": ["-vn", "-acodec", "libvorbis", "-q:a", "4"],
    "mp4": ["-vcodec", "libx264", "-preset", "veryfast", "-crf", "26", "-acodec", "aac", "-b:a", "128k"],
    "webm": ["-vcodec", "libvpx-vp9", "-deadline", "realtime", "-cpu-used", "4", "-crf", "32", "-b:v", "0", "-acodec", "libopus"],
    "gif": ["-vf", "fps=10,scale=480:-1:flags=lanczos", "-loop", "0"],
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
    target_ext = format.lower().strip().lstrip(".")
    if target_ext not in FORMAT_OPTIONS:
        raise HTTPException(
            status_code=400,
            detail=f"未対応のフォーマットです: {target_ext} (対応: {', '.join(FORMAT_OPTIONS.keys())})"
        )

    # 一時作業ディレクトリを作成
    work_dir = tempfile.mkdtemp(prefix="ffmpeg_")
    input_filename = file.filename or f"input_{uuid.uuid4().hex}"
    input_path = os.path.join(work_dir, f"in_{input_filename}")
    base_name = os.path.splitext(input_filename)[0]
    output_filename = f"{base_name}.{target_ext}"
    output_path = os.path.join(work_dir, output_filename)

    try:
        # メモリを圧迫しないようチャンク単位でディスクへ保存
        with open(input_path, "wb") as buffer:
            while chunk := await file.read(1024 * 1024):  # 1MBずつ書き込み
                buffer.write(chunk)

        # Render無料枠（512MB RAM）で落ちないようスレッド数を1に制限して実行
        cmd = [
            "ffmpeg",
            "-y",
            "-threads", "1",
            "-i", input_path,
            *FORMAT_OPTIONS[target_ext],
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

        # レスポンス送信完了後に一時ファイルを自動削除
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
