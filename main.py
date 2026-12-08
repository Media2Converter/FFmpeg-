import os
import shutil
import subprocess
import tempfile
import uuid
from typing import Optional
from fastapi import FastAPI, File, Form, UploadFile, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

app = FastAPI(title="FFmpeg RAW-Compatible Converter API")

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
    return {"status": "ok", "message": "FFmpeg RAW-Compatible Server is running"}

def resolve_acodec(acodec: Optional[str], target_ext: str) -> Optional[str]:
    if not acodec or acodec.lower() in ["none", "null", ""]:
        if target_ext == "raw":
            return "pcm_s16le"
        return None
    if acodec.lower() == "vn":
        return None

    ac_lower = acodec.lower().strip()
    if ac_lower in ["opus"]:
        return "libopus"
    elif ac_lower in ["ogg", "vorbis"]:
        return "libvorbis"
    elif ac_lower in ["mp3"]:
        return "libmp3lame"
    elif ac_lower in ["eac3"]:
        return "eac3"
    elif ac_lower in ["ac3"]:
        return "ac3"
    elif ac_lower in ["aac"]:
        return "aac"
    elif ac_lower in ["amr_nb", "amr-nb"]:
        return "libopencore_amrnb"
    elif ac_lower in ["amr_wb", "amr-wb"]:
        return "libopencore_amrwb"
    elif "pcm" in ac_lower or "adpcm" in ac_lower:
        if "8" in ac_lower:
            return "pcm_u8"
        elif "24" in ac_lower:
            return "pcm_s24le"
        elif "32" in ac_lower:
            return "pcm_s32le"
        elif "adpcm" in ac_lower:
            return "adpcm_ms"
        else:
            return "pcm_s16le"
    return acodec

def build_atempo_filters(speed_val: float) -> list[str]:
    # atempoは0.5〜2.0の範囲で指定する必要があるため分割して連結
    filters = []
    rem = speed_val
    while rem > 2.0:
        filters.append("atempo=2.0")
        rem /= 2.0
    while rem < 0.5:
        filters.append("atempo=0.5")
        rem /= 0.5
    filters.append(f"atempo={rem:.6g}")
    return filters

@app.post("/convert")
async def convert_media(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    format: str = Form(...),
    vcodec: Optional[str] = Form(None),
    pix_fmt: Optional[str] = Form(None),
    aspect: Optional[str] = Form(None),
    resolution: Optional[str] = Form(None),
    video_bitrate: Optional[str] = Form(None),
    fps: Optional[str] = Form(None),
    start_time: Optional[str] = Form(None),
    end_time: Optional[str] = Form(None),
    speed: Optional[str] = Form(None),
    acodec: Optional[str] = Form(None),
    audio_bitrate: Optional[str] = Form(None),
    channels: Optional[str] = Form(None),
    sample_rate: Optional[str] = Form(None),
    volume: Optional[str] = Form(None)
):
    target_ext = format.lower().strip().lstrip(".")
    is_raw = (target_ext == "raw")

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
            cmd.extend(["-ss", str(start_time).strip()])

        cmd.extend(["-i", input_path])

        # 終了時間 (-to)
        if end_time and end_time.lower() not in ["none", "null", ""]:
            cmd.extend(["-to", str(end_time).strip()])

        spd_float: Optional[float] = None
        if speed and speed.lower() not in ["none", "null", ""]:
            try:
                val = float(str(speed).strip())
                if val > 0:
                    spd_float = val
            except ValueError:
                pass

        # --- RAW変換モード（指定された音声系パラメータのみ反映し、他はサーバー側で互換性優先設定） ---
        if is_raw:
            cmd.append("-vn")

            real_acodec = resolve_acodec(acodec, target_ext) or "pcm_s16le"
            cmd.extend(["-acodec", real_acodec])

            # 互換性優先：チャンネル数・サンプルレートはサーバー側で標準互換値（2ch / 44100Hz）を基本とし、指定があれば反映
            if channels and channels.lower() not in ["none", "null", ""]:
                cmd.extend(["-ac", str(channels).strip()])
            else:
                cmd.extend(["-ac", "2"])

            if sample_rate and sample_rate.lower() not in ["none", "null", ""]:
                cmd.extend(["-ar", str(sample_rate).strip()])
            else:
                cmd.extend(["-ar", "44100"])

            audio_filters = []
            if volume and volume.lower() not in ["none", "null", ""]:
                vol_str = str(volume).strip()
                if not vol_str.lower().endswith("db"):
                    vol_str += "dB"
                audio_filters.append(f"volume={vol_str}")

            if spd_float is not None:
                audio_filters.extend(build_atempo_filters(spd_float))

            if audio_filters:
                cmd.extend(["-af", ",".join(audio_filters)])

            if audio_bitrate and audio_bitrate.lower() not in ["none", "null", ""]:
                cmd.extend(["-b:a", str(audio_bitrate).strip()])

            # RAWストリーム出力フォーマット（-f rawvideo / -f s16le 等を明示してコンテナヘッダ不整合を防止）
            if real_acodec.startswith("pcm_"):
                pcm_fmt_map = {
                    "pcm_s16le": "s16le",
                    "pcm_s24le": "s24le",
                    "pcm_s32le": "s32le",
                    "pcm_u8": "u8",
                    "pcm_s16be": "s16be",
                }
                raw_fmt = pcm_fmt_map.get(real_acodec)
                if raw_fmt:
                    cmd.extend(["-f", raw_fmt])
            else:
                cmd.extend(["-f", "data"])

        # --- 通常変換モード ---
        else:
            video_filters = []
            if spd_float is not None and has_video_stream:
                video_filters.append(f"setpts=PTS/{spd_float}")

            if has_video_stream and vcodec and vcodec.lower() not in ["none", "null", "", "an"]:
                vc_lower = vcodec.lower().strip()
                if vc_lower in ["h.264", "h264"]:
                    real_vcodec = "libx264"
                elif vc_lower in ["h.265", "h265", "hevc"]:
                    real_vcodec = "libx265"
                elif vc_lower in ["h.263", "h263"]:
                    real_vcodec = "h263"
                elif vc_lower in ["divx", "mpeg-4", "mpeg4"]:
                    real_vcodec = "mpeg4"
                elif vc_lower in ["mjpeg"]:
                    real_vcodec = "mjpeg"
                else:
                    real_vcodec = vcodec

                cmd.extend(["-vcodec", real_vcodec])
                if vc_lower == "divx":
                    cmd.extend(["-vtag", "DX50"])

                if pix_fmt and pix_fmt.lower() not in ["none", "null", ""]:
                    cmd.extend(["-pix_fmt", str(pix_fmt).strip()])
                if aspect and aspect.lower() not in ["none", "null", ""]:
                    cmd.extend(["-aspect", str(aspect).strip()])
                if resolution and resolution.lower() not in ["none", "null", ""]:
                    cmd.extend(["-s", str(resolution).strip()])
                if fps and fps.lower() not in ["none", "null", ""]:
                    cmd.extend(["-r", str(fps).strip()])
                if video_bitrate and video_bitrate.lower() not in ["none", "null", ""]:
                    cmd.extend(["-b:v", str(video_bitrate).strip()])
                if video_filters:
                    cmd.extend(["-vf", ",".join(video_filters)])
                if target_ext in ["mp4", "m4v", "mov"]:
                    cmd.extend(["-movflags", "+faststart"])
            else:
                cmd.append("-vn")

            real_acodec = resolve_acodec(acodec, target_ext)
            if real_acodec:
                cmd.extend(["-acodec", real_acodec])

                if channels and channels.lower() not in ["none", "null", ""]:
                    cmd.extend(["-ac", str(channels).strip()])
                if sample_rate and sample_rate.lower() not in ["none", "null", ""]:
                    cmd.extend(["-ar", str(sample_rate).strip()])

                audio_filters = []
                if volume and volume.lower() not in ["none", "null", ""]:
                    vol_str = str(volume).strip()
                    if not vol_str.lower().endswith("db"):
                        vol_str += "dB"
                    audio_filters.append(f"volume={vol_str}")
                if spd_float is not None:
                    audio_filters.extend(build_atempo_filters(spd_float))
                if audio_filters:
                    cmd.extend(["-af", ",".join(audio_filters)])

                if audio_bitrate and audio_bitrate.lower() not in ["none", "null", ""]:
                    cmd.extend(["-b:a", str(audio_bitrate).strip()])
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
            error_msg = result.stderr.strip()
            print(f"FFmpegエラー詳細:\n{error_msg}")
            cleanup_dir(work_dir)
            raise HTTPException(
                status_code=500,
                detail=f"FFmpegエラー: {error_msg[-1000:]}"
            )

        background_tasks.add_task(cleanup_dir, work_dir)

        mime_map = {
            "mp4": "video/mp4", "m4v": "video/x-m4v", "mov": "video/quicktime",
            "avi": "video/x-msvideo", "mkv": "video/x-matroska", "webm": "video/webm",
            "3gp": "video/3gpp", "3g2": "video/3gpp2", "gif": "image/gif",
            "mp3": "audio/mpeg", "wav": "audio/wav", "aac": "audio/aac",
            "ogg": "audio/ogg", "opus": "audio/opus", "flac": "audio/flac",
            "aiff": "audio/aiff", "ac3": "audio/ac3", "eac3": "audio/eac3",
            "amr": "audio/amr", "raw": "application/octet-stream"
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
