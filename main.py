import os
import shutil
import subprocess
import tempfile
import uuid
from typing import Optional
from fastapi import FastAPI, File, Form, UploadFile, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

app = FastAPI(title="FFmpeg Strict Spec Converter API")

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
    return {"status": "ok", "message": "FFmpeg Strict Spec Server is running"}

@app.post("/convert")
async def convert_media(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    format: str = Form(...),
    # フロントエンドから送られてくるすべてのスペック（指定がない場合はNone）
    vcodec: Optional[str] = Form(None),
    acodec: Optional[str] = Form(None),
    resolution: Optional[str] = Form(None),
    video_bitrate: Optional[str] = Form(None),
    audio_bitrate: Optional[str] = Form(None),
    fps: Optional[str] = Form(None)
):
    target_ext = format.lower().strip().lstrip(".")
    
    # ログに出力してフロントエンドから何が送られてきたかRender上で確認できるようにする
    print(f"--- 変換リクエスト受信 ---")
    print(f"ファイル名: {file.filename}, 出力形式: {target_ext}")
    print(f"vcodec: {vcodec}, acodec: {acodec}, resolution: {resolution}")
    print(f"video_bitrate: {video_bitrate}, audio_bitrate: {audio_bitrate}, fps: {fps}")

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

        # 基本コマンドの組み立て（上書きを防ぐため余計なデフォルト付与を排除）
        cmd = ["ffmpeg", "-y", "-threads", "1", "-i", input_path]

        # 1. ビデオコーデックの適用（フロントエンドの指定をそのまま使用）
        if vcodec and vcodec.lower() not in ["none", "null", ""]:
            cmd.extend(["-vcodec", vcodec])
            
            # 互換性のための最低限のピクセルフォーマット（yuv420p）のみ保証
            cmd.extend(["-pix_fmt", "yuv420p"])

            # 解像度の指定があれば適用
            if resolution and resolution.lower() not in ["none", "null", ""]:
                cmd.extend(["-s", resolution])

            # フレームレートの指定があれば適用
            if fps and fps.lower() not in ["none", "null", ""]:
                cmd.extend(["-r", str(fps)])

            # 動画ビットレートの指定があれば適用
            if video_bitrate and video_bitrate.lower() not in ["none", "null", ""]:
                cmd.extend(["-b:v", video_bitrate])
            else:
                cmd.extend(["-crf", "24"]) # ビットレート未指定時は標準画質プリセット

            # MP4/MOV系の場合は再生互換性（faststart）を付与
            if target_ext in ["mp4", "m4v", "mov"]:
                cmd.extend(["-movflags", "+faststart"])
        else:
            # 動画なし（音声のみ抽出する場合）
            cmd.append("-vn")

        # 2. オーディオコーデックの適用（フロントエンドの指定をそのまま使用）
        if acodec and acodec.lower() not in ["none", "null", ""]:
            cmd.extend(["-acodec", acodec])

            # 音声ビットレートの指定があれば適用
            if audio_bitrate and audio_bitrate.lower() not in ["none", "null", ""]:
                cmd.extend(["-b:a", audio_bitrate])
            else:
                if target_ext not in ["wav", "flac", "aiff", "raw"]:
                    cmd.extend(["-b:a", "128k"])
        else:
            # 音声なし
            cmd.append("-an")

        # 3. 出力ファイルのフォーマット強制指定と出力パス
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

        # 各フォーマットに応じた正しいMIMEタイプを自動判定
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
