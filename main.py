import os
import shutil
import subprocess
import tempfile
import uuid
from typing import Optional
import numpy as np
from fastapi import FastAPI, File, Form, UploadFile, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

app = FastAPI(title="FFmpeg + NumPy Full Converter API")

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


def is_empty_param(val: Optional[str]) -> bool:
    if val is None:
        return True
    s = str(val).strip().lower()
    return s in ["", "none", "null", "undefined", "nan"]


def parse_time_to_seconds(t_str: Optional[str]) -> Optional[float]:
    if is_empty_param(t_str):
        return None
    s = str(t_str).strip()
    try:
        if ":" in s:
            parts = [float(p) for p in s.split(":")]
            if len(parts) == 3:
                return parts[0] * 3600 + parts[1] * 60 + parts[2]
            elif len(parts) == 2:
                return parts[0] * 60 + parts[1]
        return float(s)
    except ValueError:
        return None


def extract_ffmpeg_error(stderr_text: str) -> str:
    if not stderr_text:
        return "FFmpegからエラー出力がありませんでした。"
    keywords = (
        "error", "invalid", "unknown", "unable", "failed",
        "not found", "could not", "unsupported", "must be",
        "does not", "aborting", "smaller than"
    )
    matched_lines = []
    for line in stderr_text.splitlines():
        s = line.strip()
        if not s or s.startswith("--enable-") or s.startswith("libav"):
            continue
        if any(k in s.lower() for k in keywords):
            matched_lines.append(s)
    if matched_lines:
        return "\n".join(matched_lines[-15:])
    return stderr_text.strip()[-1000:]


@app.get("/")
def health_check():
    return {"status": "ok", "message": "FFmpeg Converter Server is running"}


def parse_low_bit_pcm(ac_lower: str) -> Optional[int]:
    if "adpcm" in ac_lower:
        return None
    normalized = ac_lower.replace("_", " ").replace("-", " ")
    tokens = normalized.split()
    has_pcm = "pcm" in tokens or "bit" in ac_lower
    if not has_pcm:
        return None
    for b in (1, 2, 3, 4):
        if f"{b}bit" in ac_lower.replace(" ", "") or f"{b}" in tokens:
            if b == 1 and ("16" in ac_lower or "32" in ac_lower):
                continue
            if b == 2 and "24" in ac_lower:
                continue
            return b
    return None


def resolve_acodec(acodec: Optional[str], target_ext: str) -> tuple[Optional[str], Optional[int]]:
    if is_empty_param(acodec):
        if target_ext == "raw":
            return "pcm_s16le", None
        if target_ext == "wav":
            return "pcm_s16le", None
        return None, None
    if str(acodec).strip().lower() == "vn":
        return None, None

    ac_lower = str(acodec).lower().strip()
    low_bits = parse_low_bit_pcm(ac_lower)
    if low_bits is not None:
        return "pcm_s16le", low_bits

    if ac_lower in ["opus"]:
        return "libopus", None
    elif ac_lower in ["ogg", "vorbis"]:
        return "libvorbis", None
    elif ac_lower in ["mp3"]:
        return "libmp3lame", None
    elif ac_lower in ["eac3"]:
        return "eac3", None
    elif ac_lower in ["ac3"]:
        return "ac3", None
    elif ac_lower in ["aac"]:
        return "aac", None
    elif ac_lower in ["amr_nb", "amr-nb", "amrnb"]:
        return "libopencore_amrnb", None
    elif ac_lower in ["amr_wb", "amr-wb", "amrwb"]:
        return "libopencore_amrwb", None
    elif "adpcm" in ac_lower:
        return "adpcm_ms", None
    elif "pcm" in ac_lower:
        if "8" in ac_lower:
            return "pcm_u8", None
        elif "24" in ac_lower:
            return "pcm_s24le", None
        elif "32" in ac_lower:
            return "pcm_s32le", None
        else:
            return "pcm_s16le", None

    return str(acodec).strip(), None


def build_atempo_filters(speed_val: float) -> list[str]:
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


def build_audio_filters(volume: Optional[str], speed_val: Optional[float]) -> list[str]:
    filters = []
    if not is_empty_param(volume):
        vol_str = str(volume).strip()
        if not vol_str.lower().endswith("db"):
            vol_str += "dB"
        filters.append(f"volume={vol_str}")
    if speed_val is not None and speed_val > 0:
        filters.extend(build_atempo_filters(speed_val))
    return filters


def quantize_s16le_low_bit(s16_bytes: bytes, bits: int) -> bytes:
    """
    16bit符号付きPCM (s16le) を 1〜4bit 相当（2〜16階調、中心0対称）に量子化し、
    再生互換性の高い s16le バイト列として返す。
    """
    samples = np.frombuffer(s16_bytes, dtype="<i2")
    if samples.size == 0:
        return b""

    # [-1.0, 1.0] に正規化
    norm = np.clip(samples.astype(np.float32) / 32768.0, -1.0, 0.9999695)
    levels = (1 << bits) - 1  # 1bit:1, 2bit:3, 3bit:7, 4bit:15

    # [0, 1] -> [0, levels] に量子化して [-1.0, 1.0] へ戻す
    u01 = (norm + 1.0) * 0.5
    q = np.round(u01 * levels)
    reconstructed = (q / levels) * 2.0 - 1.0

    out_s16 = np.clip(np.round(reconstructed * 32767.0), -32768, 32767).astype("<i2")
    return out_s16.tobytes()


def pack_s16le_low_bit_raw(s16_bytes: bytes, bits: int) -> bytes:
    """
    RAW出力用に 1〜4bit に量子化してビットパッキングする（サイズを 1/8〜1/2 に削減）。
    """
    samples = np.frombuffer(s16_bytes, dtype="<i2")
    if samples.size == 0:
        return b""

    norm = np.clip(samples.astype(np.float32) / 32768.0, -1.0, 0.9999695)
    levels = (1 << bits) - 1
    u01 = (norm + 1.0) * 0.5
    quantized = np.clip(np.round(u01 * levels), 0, levels).astype(np.uint8)

    if bits == 4:
        if len(quantized) % 2 != 0:
            quantized = np.append(quantized, 0)
        hi = (quantized[0::2].astype(np.uint16) << 4) & 0xF0
        lo = quantized[1::2].astype(np.uint16) & 0x0F
        return (hi | lo).astype(np.uint8).tobytes()

    elif bits == 2:
        pad = (-len(quantized)) % 4
        if pad:
            quantized = np.pad(quantized, (0, pad))
        b0 = (quantized[0::4].astype(np.uint16) << 6) & 0xC0
        b1 = (quantized[1::4].astype(np.uint16) << 4) & 0x30
        b2 = (quantized[2::4].astype(np.uint16) << 2) & 0x0C
        b3 = quantized[3::4].astype(np.uint16) & 0x03
        return (b0 | b1 | b2 | b3).astype(np.uint8).tobytes()

    elif bits == 1:
        bit_vals = (quantized > 0).astype(np.uint8)
        return np.packbits(bit_vals, bitorder="big").tobytes()

    elif bits == 3:
        out = bytearray()
        bit_buf = 0
        bit_count = 0
        for val in quantized.tolist():
            bit_buf = (bit_buf << 3) | (int(val) & 0x07)
            bit_count += 3
            while bit_count >= 8:
                bit_count -= 8
                out.append((bit_buf >> bit_count) & 0xFF)
                bit_buf &= (1 << bit_count) - 1
        if bit_count > 0:
            out.append((bit_buf << (8 - bit_count)) & 0xFF)
        return bytes(out)

    return quantized.tobytes()


def append_time_args_before_input(cmd: list[str], start_sec: Optional[float]):
    if start_sec is not None and start_sec > 0:
        cmd.extend(["-ss", f"{start_sec:.6g}"])


def append_end_time_after_input(cmd: list[str], start_sec: Optional[float], end_sec: Optional[float]):
    effective_start = start_sec if (start_sec is not None and start_sec > 0) else 0.0
    if end_sec is not None and end_sec > 0 and end_sec > effective_start:
        cmd.extend(["-to", f"{end_sec:.6g}"])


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

        start_sec = parse_time_to_seconds(start_time)
        end_sec = parse_time_to_seconds(end_time)

        spd_float: Optional[float] = None
        if not is_empty_param(speed):
            try:
                val = float(str(speed).strip())
                if val > 0:
                    spd_float = val
            except ValueError:
                pass

        real_acodec, low_bits = resolve_acodec(acodec, target_ext)

        # --- 1〜4bit PCM 専用パイプライン ---
        if low_bits is not None:
            temp_s16_path = os.path.join(work_dir, "temp_s16.raw")
            cmd = ["ffmpeg", "-y", "-threads", "1"]
            append_time_args_before_input(cmd, start_sec)
            cmd.extend(["-i", input_path])
            append_end_time_after_input(cmd, start_sec, end_sec)

            ch_val = str(channels).strip() if not is_empty_param(channels) else "2"
            sr_val = str(sample_rate).strip() if not is_empty_param(sample_rate) else "44100"

            audio_filters = build_audio_filters(volume, spd_float)
            audio_filters.append("aformat=sample_fmts=s16")

            cmd.extend([
                "-vn",
                "-ac", ch_val,
                "-ar", sr_val,
                "-af", ",".join(audio_filters),
                "-f", "s16le",
                temp_s16_path
            ])
            print(f"実行コマンド(1-4bit前処理): {' '.join(cmd)}")

            res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=300)
            if res.returncode != 0 or not os.path.exists(temp_s16_path):
                err_detail = extract_ffmpeg_error(res.stderr)
                print(f"FFmpeg前処理エラー:\n{res.stderr}")
                cleanup_dir(work_dir)
                raise HTTPException(status_code=500, detail=f"FFmpegエラー: {err_detail}")

            with open(temp_s16_path, "rb") as f:
                raw_s16 = f.read()

            if len(raw_s16) == 0:
                cleanup_dir(work_dir)
                raise HTTPException(status_code=400, detail="変換対象の音声データが空です（開始・終了時間の指定を確認してください）。")

            if is_raw:
                packed_bytes = pack_s16le_low_bit_raw(raw_s16, low_bits)
                with open(output_path, "wb") as f:
                    f.write(packed_bytes)
            else:
                quantized_s16 = quantize_s16le_low_bit(raw_s16, low_bits)
                quantized_s16_path = os.path.join(work_dir, "quantized_s16.raw")
                with open(quantized_s16_path, "wb") as f:
                    f.write(quantized_s16)

                out_ext = target_ext if target_ext in ["wav", "aiff", "aif"] else "wav"
                output_filename = f"{base_name}.{out_ext}"
                output_path = os.path.join(work_dir, output_filename)

                wrap_codec = "pcm_s16be" if out_ext in ["aiff", "aif"] else "pcm_s16le"
                wrap_cmd = [
                    "ffmpeg", "-y", "-threads", "1",
                    "-f", "s16le", "-ar", sr_val, "-ac", ch_val,
                    "-i", quantized_s16_path,
                    "-acodec", wrap_codec,
                    output_path
                ]
                wrap_res = subprocess.run(wrap_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=300)
                if wrap_res.returncode != 0 or not os.path.exists(output_path) or os.path.getsize(output_path) == 0:
                    err_detail = extract_ffmpeg_error(wrap_res.stderr)
                    print(f"FFmpegコンテナ出力エラー:\n{wrap_res.stderr}")
                    cleanup_dir(work_dir)
                    raise HTTPException(status_code=500, detail=f"FFmpegエラー: {err_detail}")

        # --- 通常のFFmpeg変換パイプライン ---
        else:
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
            append_time_args_before_input(cmd, start_sec)
            cmd.extend(["-i", input_path])
            append_end_time_after_input(cmd, start_sec, end_sec)

            if is_raw:
                cmd.append("-vn")
                ac_out = real_acodec or "pcm_s16le"
                cmd.extend(["-acodec", ac_out])

                if not is_empty_param(channels):
                    cmd.extend(["-ac", str(channels).strip()])
                else:
                    cmd.extend(["-ac", "2"])

                if not is_empty_param(sample_rate):
                    cmd.extend(["-ar", str(sample_rate).strip()])
                else:
                    cmd.extend(["-ar", "44100"])

                audio_filters = build_audio_filters(volume, spd_float)
                if audio_filters:
                    cmd.extend(["-af", ",".join(audio_filters)])

                if not is_empty_param(audio_bitrate):
                    cmd.extend(["-b:a", str(audio_bitrate).strip()])

                pcm_fmt_map = {
                    "pcm_s16le": "s16le",
                    "pcm_s24le": "s24le",
                    "pcm_s32le": "s32le",
                    "pcm_u8": "u8",
                    "pcm_s16be": "s16be",
                }
                raw_fmt = pcm_fmt_map.get(ac_out)
                cmd.extend(["-f", raw_fmt if raw_fmt else "data"])

            else:
                video_filters = []
                if spd_float is not None and has_video_stream:
                    video_filters.append(f"setpts=PTS/{spd_float:.6g}")

                if has_video_stream and not is_empty_param(vcodec) and str(vcodec).strip().lower() != "an":
                    vc_lower = str(vcodec).lower().strip()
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
                        real_vcodec = str(vcodec).strip()

                    cmd.extend(["-vcodec", real_vcodec])
                    if vc_lower == "divx":
                        cmd.extend(["-vtag", "DX50"])

                    if not is_empty_param(pix_fmt):
                        cmd.extend(["-pix_fmt", str(pix_fmt).strip()])
                    if not is_empty_param(aspect):
                        cmd.extend(["-aspect", str(aspect).strip()])
                    if not is_empty_param(resolution):
                        cmd.extend(["-s", str(resolution).strip()])
                    if not is_empty_param(fps):
                        cmd.extend(["-r", str(fps).strip()])
                    if not is_empty_param(video_bitrate):
                        cmd.extend(["-b:v", str(video_bitrate).strip()])
                    if video_filters:
                        cmd.extend(["-vf", ",".join(video_filters)])
                    if target_ext in ["mp4", "m4v", "mov"]:
                        cmd.extend(["-movflags", "+faststart"])
                else:
                    cmd.append("-vn")

                if real_acodec:
                    cmd.extend(["-acodec", real_acodec])
                    if not is_empty_param(channels):
                        cmd.extend(["-ac", str(channels).strip()])
                    if not is_empty_param(sample_rate):
                        cmd.extend(["-ar", str(sample_rate).strip()])

                    audio_filters = build_audio_filters(volume, spd_float)
                    if audio_filters:
                        cmd.extend(["-af", ",".join(audio_filters)])

                    if not is_empty_param(audio_bitrate):
                        cmd.extend(["-b:a", str(audio_bitrate).strip()])
                else:
                    cmd.append("-an")

            cmd.extend(["-threads", "1", output_path])
            print(f"実行コマンド: {' '.join(cmd)}")

            result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=300)
            if result.returncode != 0 or not os.path.exists(output_path) or os.path.getsize(output_path) == 0:
                err_detail = extract_ffmpeg_error(result.stderr)
                print(f"FFmpegエラー詳細:\n{result.stderr}")
                cleanup_dir(work_dir)
                raise HTTPException(status_code=500, detail=f"FFmpegエラー: {err_detail}")

        background_tasks.add_task(cleanup_dir, work_dir)

        actual_ext = os.path.splitext(output_filename)[1].lower().lstrip(".")
        mime_map = {
            "mp4": "video/mp4", "m4v": "video/x-m4v", "mov": "video/quicktime",
            "avi": "video/x-msvideo", "mkv": "video/x-matroska", "webm": "video/webm",
            "3gp": "video/3gpp", "3g2": "video/3gpp2", "gif": "image/gif",
            "mp3": "audio/mpeg", "wav": "audio/wav", "aac": "audio/aac",
            "ogg": "audio/ogg", "opus": "audio/opus", "flac": "audio/flac",
            "aiff": "audio/aiff", "aif": "audio/aiff", "ac3": "audio/ac3",
            "eac3": "audio/eac3", "amr": "audio/amr", "raw": "application/octet-stream"
        }
        mime_type = mime_map.get(actual_ext, "application/octet-stream")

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
