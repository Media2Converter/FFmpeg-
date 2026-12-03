import os
import shutil
import subprocess
import tempfile
import uuid
from typing import Optional
from fastapi import FastAPI, File, Form, UploadFile, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

app = FastAPI(title="FFmpeg Strict 14-Param Converter API")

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
    return {"status": "ok", "message": "FFmpeg Strict 14-Param Server is running"}

@app.post("/convert")
async def convert_media(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    format: str = Form(...),
    # --- ご要望の14項目パラメータ ---
    vcodec: Optional[str] = Form(None),         # 1. ビデオコーデック
    pix_fmt: Optional[str] = Form(None),        # 2. ピクセル形式
    aspect: Optional[str] = Form(None),         # 3. 縦横比
    resolution: Optional[str] = Form(None),     # 4. 解像度
    video_bitrate: Optional[str] = Form(None),  # 5. ビデオビットレート
    fps: Optional[str] = Form(None),            # 6. フレームレート
    start_time: Optional[str] = Form(None),     # 7. 開始時間
    end_time: Optional[str] = Form(None),       # 8. 終了時間
    speed: Optional[str] = Form(None),          # 9. 再生速度
    acodec: Optional[str] = Form(None),         # 10. オーディオコーデック
    audio_bitrate: Optional[str] = Form(None),  # 11. オーディオビットレート
    channels: Optional[str] = Form(None),       # 12. チャンネル数
    sample_rate: Optional[str] = Form(None),    # 13. サンプリング
    volume: Optional[str] = Form(None)          # 14. 音量 (dB)
):
    target_ext = format.lower().strip().lstrip(".")
    
    print(f"--- 変換リクエスト受信 ---")
    print(f"ファイル: {file.filename} -> 形式: {target_ext}")
    print(f"1.vcodec: {vcodec}, 2.pix_fmt: {pix_fmt}, 3.aspect: {aspect}, 4.resolution: {resolution}")
    print(f"5.v_bitrate: {video_bitrate}, 6.fps: {fps}, 7.start: {start_time}, 8.end: {end_time}")
    print(f"9.speed: {speed}, 10.acodec: {acodec}, 11.a_bitrate: {audio_bitrate}")
    print(f"12.channels: {channels}, 13.sample_rate: {sample_rate}, 14.volume: {volume}")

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

        # 入力ストリームの有無を確認
        probe_cmd = [
            "ffprobe", "-v", "error",
            "-select_streams", "v:0",
            "-show_entries", "stream=codec_type",
            "-of", "default=noprint_wrappers=1:nokey=1",
            input_path
        ]
        probe_res = subprocess.run(probe_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        has_video_stream = bool(probe_res.stdout.strip())

        # FFmpegコマンドの組み立て開始
        cmd = ["ffmpeg", "-y", "-threads", "1"]

        # 7. 開始時間 (-ss) は入力ファイルの前に配置
        if start_time and start_time.lower() not in ["none", "null", ""]:
            cmd.extend(["-ss", str(start_time)])

        cmd.extend(["-i", input_path])

        # 8. 終了時間 (-to)
        if end_time and end_time.lower() not in ["none", "null", ""]:
            cmd.extend(["-to", str(end_time)])

        # --- 映像フィルターおよびオプションの構築 ---
        video_filters = []

        # 9. 再生速度 (ビデオ用 setpts)
        if speed and speed.lower() not in ["none", "null", ""] and has_video_stream:
            try:
                spd_val = float(speed)
                if spd_val > 0:
                    video_filters.append(f"setpts=PTS/{spd_val}")
            except ValueError:
                pass

        if has_video_stream and vcodec and vcodec.lower() not in ["none", "null", "", "an"]:
            # 1. ビデオコーデック
            cmd.extend(["-vcodec", vcodec])

            # 2. ピクセル形式
            if pix_fmt and pix_fmt.lower() not in ["none", "null", ""]:
                cmd.extend(["-pix_fmt", pix_fmt])

            # 3. 縦横比
            if aspect and aspect.lower() not in ["none", "null", ""]:
                cmd.extend(["-aspect", aspect])

            # 4. 解像度
            if resolution and resolution.lower() not in ["none", "null", ""]:
                cmd.extend(["-s", resolution])

            # 6. フレームレート
            if fps and fps.lower() not in ["none", "null", ""]:
                cmd.extend(["-r", str(fps)])

            # 5. ビデオビットレート（指定がなければ品質優先でCRF維持、指定があれば厳守）
            if video_bitrate and video_bitrate.lower() not in ["none", "null", ""]:
                cmd.extend(["-b:v", video_bitrate])

            # 映像フィルター適用
            if video_filters:
                cmd.extend(["-vf", ",".join(video_filters)])

            # MP4/MOV系の場合は互換性のためfaststart付与
            if target_ext in ["mp4", "m4v", "mov"]:
                cmd.extend(["-movflags", "+faststart"])
        else:
            cmd.append("-vn")

        # --- 音声フィルターおよびオプションの構築 ---
        audio_filters = []

        # 14. 音量 (dB指定対応 例: "3dB", "-2dB" や数値のみの場合はそのままvolumeフィルタへ)
        if volume and volume.lower() not in ["none", "null", ""]:
            vol_str = str(volume).strip()
            if not vol_str.lower().endswith("db"):
                vol_str += "dB"
            audio_filters.append(f"volume={vol_str}")

        # 9. 再生速度 (オーディオ用 atempo)
        if speed and speed.lower() not in ["none", "null", ""]:
            try:
                spd_val = float(speed)
                if spd_val > 0:
                    audio_filters.append(f"atempo={spd_val}")
            except ValueError:
                pass

        if acodec and acodec.lower() not in ["none", "null", "", "vn"]:
            # 10. オーディオコーデック
            cmd.extend(["-acodec", acodec])

            # 12. チャンネル数
            if channels and channels.lower() not in ["none", "null", ""]:
                cmd.extend(["-ac", str(channels)])

            # 13. サンプリングレート
            if sample_rate and sample_rate.lower() not in ["none", "null", ""]:
                cmd.extend(["-ar", str(sample_rate)])

            # 音声フィルター適用
            if audio_filters:
                cmd.extend(["-af", ",".join(audio_filters)])

            # 11. オーディオビットレート
            if audio_bitrate and audio_bitrate.lower() not in ["none", "null", ""]:
                cmd.extend(["-b:a", audio_bitrate])
        else:
            cmd.append("-an")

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
