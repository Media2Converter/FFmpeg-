import os
import shutil
import subprocess
import tempfile
import uuid
from typing import Optional
from fastapi import FastAPI, File, Form, UploadFile, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

app = FastAPI(title="FFmpeg Dynamic Spec Converter API")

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

# 各フォーマットのデフォルト標準設定（フロントエンドからの指定がない場合に使用）
DEFAULT_FORMAT_CONFIGS = {
    "mp4":  {"ext": "mp4",  "mime": "video/mp4",  "vcodec": "libx264", "acodec": "aac", "container": "mp4"},
    "m4v":  {"ext": "m4v",  "mime": "video/x-m4v", "vcodec": "libx264", "acodec": "aac", "container": "ipod"},
    "mov":  {"ext": "mov",  "mime": "video/quicktime", "vcodec": "libx264", "acodec": "aac", "container": "mov"},
    "avi":  {"ext": "avi",  "mime": "video/x-msvideo", "vcodec": "mpeg4", "acodec": "libmp3lame", "container": "avi"},
    "mkv":  {"ext": "mkv",  "mime": "video/x-matroska", "vcodec": "libx264", "acodec": "aac", "container": "matroska"},
    "webm": {"ext": "webm", "mime": "video/webm", "vcodec": "libvpx-vp9", "acodec": "libopus", "container": "webm"},
    "3gp":  {"ext": "3gp",  "mime": "video/3gpp",  "vcodec": "h263", "acodec": "aac", "container": "3gp"},
    "3g2":  {"ext": "3g2",  "mime": "video/3gpp2", "vcodec": "h263", "acodec": "aac", "container": "3g2"},
    "gif":  {"ext": "gif",  "mime": "image/gif",   "vcodec": "gif", "acodec": None, "container": "gif"},
    
    "mp3":    {"ext": "mp3",    "mime": "audio/mpeg",  "vcodec": None, "acodec": "libmp3lame", "container": "mp3"},
    "wav":    {"ext": "wav",    "mime": "audio/wav",   "vcodec": None, "acodec": "pcm_s16le", "container": "wav"},
    "aac":    {"ext": "aac",    "mime": "audio/aac",   "vcodec": None, "acodec": "aac", "container": "adts"},
    "ogg":    {"ext": "ogg",    "mime": "audio/ogg",   "vcodec": None, "acodec": "libvorbis", "container": "ogg"},
    "opus":   {"ext": "opus",   "mime": "audio/opus",  "vcodec": None, "acodec": "libopus", "container": "opus"},
    "flac":   {"ext": "flac",   "mime": "audio/flac",  "vcodec": None, "acodec": "flac", "container": "flac"},
    "aiff":   {"ext": "aiff",   "mime": "audio/aiff",  "vcodec": None, "acodec": "pcm_s16be", "container": "aiff"},
    "ac3":    {"ext": "ac3",    "mime": "audio/ac3",   "vcodec": None, "acodec": "ac3", "container": "ac3"},
    "eac3":   {"ext": "eac3",   "mime": "audio/eac3",  "vcodec": None, "acodec": "eac3", "container": "eac3"},
    "raw":    {"ext": "raw",    "mime": "application/octet-stream", "vcodec": None, "acodec": "pcm_s16le", "container": "s16le"},
    "amr_nb": {"ext": "amr",    "mime": "audio/amr",   "vcodec": None, "acodec": "libopencore_amrnb", "container": "amr"},
    "amr_wb": {"ext": "amr",    "mime": "audio/amr-wb", "vcodec": None, "acodec": "libopencore_amrwb", "container": "amr"},
}

def cleanup_dir(dir_path: str):
    shutil.rmtree(dir_path, ignore_errors=True)

@app.get("/")
def health_check():
    return {"status": "ok", "message": "FFmpeg Dynamic Spec Server is running"}

@app.post("/convert")
async def convert_media(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    format: str = Form(...),
    # フロントエンドから動的に送られてくるスペック（オプション）
    vcodec: Optional[str] = Form(None),
    acodec: Optional[str] = Form(None),
    resolution: Optional[str] = Form(None),  # 例: "1280x720", "640x480"
    video_bitrate: Optional[str] = Form(None),  # 例: "1M", "800k"
    audio_bitrate: Optional[str] = Form(None),  # 例: "128k", "192k"
    fps: Optional[str] = Form(None)  # 例: "30", "24"
):
    target_key = format.lower().strip().lstrip(".")
    if target_key not in DEFAULT_FORMAT_CONFIGS:
        raise HTTPException(
            status_code=400,
            detail=f"未対応のフォーマットです: {format}"
        )

    config = DEFAULT_FORMAT_CONFIGS[target_key]
    out_ext = config["ext"]
    mime_type = config["mime"]

    # コーデックの決定（フロントエンド指定があれば優先、なければデフォルト）
    final_vcodec = vcodec if vcodec else config["vcodec"]
    final_acodec = acodec if acodec else config["acodec"]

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

        # FFmpegコマンドの構築
        cmd = ["ffmpeg", "-y", "-threads", "1", "-i", input_path, "-map_metadata", "-1"]

        # コンテナフォーマット（-f）の指定
        if config["container"]:
            cmd.extend(["-f", config["container"]])

        # 動画処理の設定
        if final_vcodec and final_vcodec.lower() != "none":
            cmd.extend(["-vcodec", final_vcodec])
            
            # 互換性を保つための共通映像設定
            if final_vcodec.lower() in ["libx264", "h264"]:
                cmd.extend(["-profile:v", "main", "-level", "3.1", "-pix_fmt", "yuv420p", "-preset", "veryfast"])
            elif final_vcodec.lower() == "libvpx-vp9":
                cmd.extend(["-pix_fmt", "yuv420p", "-deadline", "realtime", "-cpu-used", "4"])

            # 解像度の指定があれば追加
            if resolution:
                cmd.extend(["-s", resolution])

            # フレームレートの指定があれば追加
            if fps:
                cmd.extend(["-r", fps])

            # 動画ビットレートの指定
            if video_bitrate:
                cmd.extend(["-b:v", video_bitrate])
            else:
                cmd.extend(["-crf", "24"])

            # MP4/MOV系の場合はストリーミング再生対応のfaststart付与
            if target_key in ["mp4", "m4v", "mov"]:
                cmd.extend(["-movflags", "+faststart"])
        else:
            # 動画なし（音声のみ抽出またはGIF等）
            cmd.append("-vn")

        # 音声処理の設定
        if final_acodec and final_acodec.lower() != "none":
            cmd.extend(["-acodec", final_acodec])
            
            # 音声フォーマットごとの標準設定
            if final_acodec.lower() == "libmp3lame":
                cmd.extend(["-id3v2_version", "3"])

            # サンプリングレートとチャンネル数の標準化（全デバイス再生互換）
            if target_key in ["amr_nb"]:
                cmd.extend(["-ar", "8000", "-ac", "1"])
            elif target_key in ["amr_wb"]:
                cmd.extend(["-ar", "16000", "-ac", "1"])
            else:
                cmd.extend(["-ar", "44100", "-ac", "2"])

            # 音声ビットレートの指定
            if audio_bitrate:
                cmd.extend(["-b:a", audio_bitrate])
            else:
                if target_key not in ["wav", "flac", "aiff", "raw"]:
                    cmd.extend(["-b:a", "128k"])

        # 出力パスの追加
        cmd.extend(["-threads", "1", output_path])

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
