import os
import shutil
import subprocess
import tempfile
import uuid
from typing import Optional
from fastapi import FastAPI, File, Form, UploadFile, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

app = FastAPI(title="FFmpeg Robust Converter API")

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

def cleanup_dir(dir_path: str):
    shutil.rmtree(dir_path, ignore_errors=True)

@app.get("/")
def health_check():
    return {"status": "ok", "message": "FFmpeg Robust Server is running"}

@app.post("/convert")
async def convert_media(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    format: str = Form(...),
    vcodec: Optional[str] = Form(None),
    acodec: Optional[str] = Form(None),
    resolution: Optional[str] = Form(None),
    video_bitrate: Optional[str] = Form(None),
    audio_bitrate: Optional[str] = Form(None),
    fps: Optional[str] = Form(None)
):
    target_ext = format.lower().strip().lstrip(".")
    
    print(f"--- 変換リクエスト受信 ---")
    print(f"ファイル名: {file.filename}, 出力形式: {target_ext}")
    print(f"vcodec: {vcodec}, acodec: {acodec}")

    work_dir = tempfile.mkdtemp(prefix="ffmpeg_")
    input_filename = file.filename or f"input_{uuid.uuid4().hex}"
    input_path = os.path.join(work_dir, f"in_{input_filename}")
    base_name = os.path.splitext(input_filename)[0]
    output_filename = f"{base_name}.{target_ext}"
    output_path = os.path.join(work_dir, output_filename)

    try:
        with open(input_path, "wb") as buffer:
            while chunk := await file.read(1024 * 1024):
                buffer.write(chunk)

        # 1. まず入力ファイルに「映像ストリーム」が含まれているかプローブ（確認）する
        probe_cmd = [
            "ffprobe", "-v", "error",
            "-select_streams", "v:0",
            "-show_entries", "stream=codec_type",
            "-of", "default=noprint_wrappers=1:nokey=1",
            input_path
        ]
        probe_res = subprocess.run(probe_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        has_video_stream = bool(probe_res.stdout.strip())

        # 基本コマンドの組み立て
        cmd = ["ffmpeg", "-y", "-threads", "1", "-i", input_path]

        # 2. 映像処理の判定
        # 入力に映像があり、かつフロントエンドから無効化（none/null）されていなければ映像を処理
        if has_video_stream and vcodec and vcodec.lower() not in ["none", "null", "", "an"]:
            cmd.extend(["-vcodec", vcodec])
            cmd.extend(["-pix_fmt", "yuv420p"])

            if resolution and resolution.lower() not in ["none", "null", ""]:
                cmd.extend(["-s", resolution])
            if fps and fps.lower() not in ["none", "null", ""]:
                cmd.extend(["-r", str(fps)])
            if video_bitrate and video_bitrate.lower() not in ["none", "null", ""]:
                cmd.extend(["-b:v", video_bitrate])
            else:
                cmd.extend(["-crf", "24"])

            if target_ext in ["mp4", "m4v", "mov"]:
                cmd.extend(["-movflags", "+faststart"])
        else:
            # 入力に映像がない場合、または音声専用フォーマット（mp3, wav等）の場合は映像を無効化
            cmd.append("-vn")

        # 3. 音声処理の判定（フロントエンド指定があればそれを優先、なければフォーマット標準のコーデックを自動補完）
        if acodec and acodec.lower() not in ["none", "null", "", "vn"]:
            cmd.extend(["-acodec", acodec])
        else:
            # 音声コーデック指定が漏れている場合の自動フォールバック（エラー防止）
            if target_ext in ["mp3"]:
                cmd.extend(["-acodec", "libmp3lame"])
            elif target_ext in ["wav", "raw"]:
                cmd.extend(["-acodec", "pcm_s16le"])
            elif target_ext in ["flac"]:
                cmd.extend(["-acodec", "flac"])
            elif target_ext in ["ogg"]:
                cmd.extend(["-acodec", "libvorbis"])
            elif target_ext in ["opus"]:
                cmd.extend(["-acodec", "libopus"])
            elif target_ext in ["aiff"]:
                cmd.extend(["-acodec", "pcm_s16be"])
            else:
                cmd.extend(["-acodec", "aac"]) # 動画コンテナ等のデフォルト音声

        # 音声ビットレート等の設定
        if audio_bitrate and audio_bitrate.lower() not in ["none", "null", ""]:
            cmd.extend(["-b:a", audio_bitrate])
        else:
            if target_ext not in ["wav", "flac", "aiff", "raw"]:
                cmd.extend(["-b:a", "128k"])

        # 出力先の指定
        cmd.extend(["-threads", "1", output_path])

        print(f"実行コマンド: {' '.join(cmd)}")

        result = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=300
        )

        if result.returncode != 0 or not os.path.exists(output_path):
            print(f"FFmpegエラー出力:\n{result.stderr}")
            cleanup_dir(work_dir)
            raise HTTPException(
                status_code=500,
                detail=f"FFmpeg変換エラー: {result.stderr[-500:]}"
            )

        background_tasks.add_task(cleanup_dir, work_dir)

        mime_map = {
            "mp4": "video/mp4", "m4v": "video/x-m4v", "mov": "video/quicktime",
            "avi": "video/x-msvideo", "mkv": "video/x-matroska", "webm": "video/webm",
            "3gp": "video/3gpp", "3g2": "video/3gpp2", "gif": "image/gif",
            "mp3": "audio/mpeg", "wav": "audio/wav", "aac": "audio/aac",
            "ogg": "audio/ogg", "opus": "audio/opus", "flac": "audio/flac",
            "aiff": "audio/aiff", "ac3": "audio/ac3", "eac3": "audio/eac3",
            "amr": "audio/amr"
        }
        mime_type = mime_map.get(target_ext, "application/octet-stream")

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
