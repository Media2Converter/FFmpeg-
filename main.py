import os
import shutil
import subprocess
import tempfile
import uuid
from typing import Optional
from fastapi import FastAPI, File, Form, UploadFile, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

app = FastAPI(title="FFmpeg Ultimate Spec Converter API")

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
    return {"status": "ok", "message": "FFmpeg Ultimate Server is running"}

@app.post("/convert")
async def convert_media(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    format: str = Form(...),
    # ユーザー指定の全パラメータ
    vcodec: Optional[str] = Form(None),         # ビデオコーデック
    pix_fmt: Optional[str] = Form(None),        # ピクセル形式
    aspect: Optional[str] = Form(None),         # 縦横比
    resolution: Optional[str] = Form(None),     # 解像度 (128x96 〜 3840x2160)
    video_bitrate: Optional[str] = Form(None),  # ビデオビットレート (1kbps 〜 32768kbps)
    fps: Optional[str] = Form(None),            # フレームレート
    start_time: Optional[str] = Form(None),     # 開始時間
    end_time: Optional[str] = Form(None),       # 終了時間
    speed: Optional[str] = Form(None),          # 再生速度
    acodec: Optional[str] = Form(None),         # オーディオコーデック
    audio_bitrate: Optional[str] = Form(None),  # オーディオビットレート (1kbps 〜 32768kbps)
    channels: Optional[str] = Form(None),       # チャンネル数
    sample_rate: Optional[str] = Form(None),    # サンプリング (1000Hz 〜 192000Hz)
    volume: Optional[str] = Form(None)          # 音量 (dB)
):
    target_ext = format.lower().strip().lstrip(".")
    
    print(f"--- 変換リクエスト受信 ---")
    print(f"ファイル: {file.filename} -> 形式: {target_ext}")
    print(f"vcodec: {vcodec}, pix_fmt: {pix_fmt}, resolution: {resolution}, v_bitrate: {video_bitrate}")
    print(f"acodec: {acodec}, a_bitrate: {audio_bitrate}, sample_rate: {sample_rate}, volume: {volume}")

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

        cmd = ["ffmpeg", "-y", "-threads", "1"]

        # 開始時間 (-ss)
        if start_time and start_time.lower() not in ["none", "null", ""]:
            cmd.extend(["-ss", str(start_time)])

        cmd.extend(["-i", input_path])

        # 終了時間 (-to)
        if end_time and end_time.lower() not in ["none", "null", ""]:
            cmd.extend(["-to", str(end_time)])

        # --- 映像パラメータの正規化と適用 ---
        video_filters = []
        if speed and speed.lower() not in ["none", "null", ""] and has_video_stream:
            try:
                spd_val = float(speed)
                if spd_val > 0:
                    video_filters.append(f"setpts=PTS/{spd_val}")
            except ValueError:
                pass

        if has_video_stream and vcodec and vcodec.lower() not in ["none", "null", "", "an"]:
            vc_lower = vcodec.lower().strip()
            # コーデック名の正規化・マッピング
            if vc_lower in ["h.264", "h264"]:
                real_vcodec = "libx264"
            elif vc_lower in ["h.265", "h265", "hevc"]:
                real_vcodec = "libx265"
            elif vc_lower in ["h.263", "h263"]:
                real_vcodec = "h263"
            elif vc_lower in ["divx"]:
                real_vcodec = "mpeg4" # DIVX互換のためmpeg4を指定しvtagを設定
            elif vc_lower in ["mpeg-4", "mpeg4"]:
                real_vcodec = "mpeg4"
            elif vc_lower in ["mjpeg"]:
                real_vcodec = "mjpeg"
            else:
                real_vcodec = vcodec

            cmd.extend(["-vcodec", real_vcodec])

            if vc_lower == "divx":
                cmd.extend(["-vtag", "DX50"])

            # ピクセル形式
            if pix_fmt and pix_fmt.lower() not in ["none", "null", ""]:
                cmd.extend(["-pix_fmt", pix_fmt])

            # 縦横比
            if aspect and aspect.lower() not in ["none", "null", ""]:
                cmd.extend(["-aspect", aspect])

            # 解像度 (128x96 〜 3840x2160 対応)
            if resolution and resolution.lower() not in ["none", "null", ""]:
                cmd.extend(["-s", resolution])

            # フレームレート
            if fps and fps.lower() not in ["none", "null", ""]:
                cmd.extend(["-r", str(fps)])

            # ビデオビットレート (1kbps 〜 32768kbps 対応)
            if video_bitrate and video_bitrate.lower() not in ["none", "null", ""]:
                cmd.extend(["-b:v", video_bitrate])

            if video_filters:
                cmd.extend(["-vf", ",".join(video_filters)])

            if target_ext in ["mp4", "m4v", "mov"]:
                cmd.extend(["-movflags", "+faststart"])
        else:
            cmd.append("-vn")

        # --- 音声パラメータの正規化と適用 ---
        audio_filters = []
        if volume and volume.lower() not in ["none", "null", ""]:
            vol_str = str(volume).strip()
            if not vol_str.lower().endswith("db"):
                vol_str += "dB"
            audio_filters.append(f"volume={vol_str}")

        if speed and speed.lower() not in ["none", "null", ""]:
            try:
                spd_val = float(speed)
                if spd_val > 0:
                    audio_filters.append(f"atempo={spd_val}")
            except ValueError:
                pass

        if acodec and acodec.lower() not in ["none", "null", "", "vn"]:
            ac_lower = acodec.lower().strip()
            # 音声コーデックの正規化・マッピング
            if ac_lower in ["opus"]:
                real_acodec = "libopus"
            elif ac_lower in ["ogg", "vorbis"]:
                real_acodec = "libvorbis"
            elif ac_lower in ["mp3"]:
                real_acodec = "libmp3lame"
            elif ac_lower in ["eac3"]:
                real_acodec = "eac3"
            elif ac_lower in ["ac3"]:
                real_acodec = "ac3"
            elif ac_lower in ["aac"]:
                real_acodec = "aac"
            elif ac_lower in ["amr_nb", "amr-nb"]:
                real_acodec = "libopencore_amrnb"
            elif ac_lower in ["amr_wb", "amr-wb"]:
                real_acodec = "libopencore_amrwb"
            elif "pcm" in ac_lower or "adpcm" in ac_lower:
                # PCM / ADPCM のビット数指定等に対応
                if "8" in ac_lower:
                    real_acodec = "pcm_u8"
                elif "24" in ac_lower:
                    real_acodec = "pcm_s24le"
                elif "32" in ac_lower:
                    real_acodec = "pcm_s32le"
                elif "adpcm" in ac_lower:
                    real_acodec = "adpcm_ms"
                else:
                    real_acodec = "pcm_s16le" # デフォルト16bit PCM
            else:
                real_acodec = acodec

            cmd.extend(["-acodec", real_acodec])

            # チャンネル数
            if channels and channels.lower() not in ["none", "null", ""]:
                cmd.extend(["-ac", str(channels)])

            # サンプリングレート (1000Hz 〜 192000Hz 対応)
            if sample_rate and sample_rate.lower() not in ["none", "null", ""]:
                cmd.extend(["-ar", str(sample_rate)])

            if audio_filters:
                cmd.extend(["-af", ",".join(audio_filters)])

            # オーディオビットレート (1kbps 〜 32768kbps 対応)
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
