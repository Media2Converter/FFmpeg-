import os
import re
import shutil
import subprocess
import tempfile
import uuid
from typing import Optional
import numpy as np
from fastapi import FastAPI, File, Form, UploadFile, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

app = FastAPI(title="FFmpeg + NumPy Full Converter API (1-4bit Signed/Unsigned PCM)")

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
    return {"status": "ok", "message": "FFmpeg Converter Server is running (1-4bit Signed/Unsigned supported)"}


def parse_low_bit_pcm(ac_lower: str) -> Optional[tuple[int, bool]]:
    """
    1〜4bit PCM 指定を解析し、(ビット数: 1〜4, is_signed: bool) を返す。
    対応例:
      pcm_s1bit, pcm_u1bit, pcm_s2bit, pcm_u2bit, pcm_s3bit, pcm_u3bit, pcm_s4bit, pcm_u4bit,
      s4bit, u4bit, pcm_4bit_signed, pcm_4bit_unsigned, 4bit signed, 4bit unsigned, pcm_4bit
    """
    if "adpcm" in ac_lower:
        return None

    # 8 / 16 / 24 / 32 / 64 bit などの標準ビット深度は対象外
    if re.search(r"(?<!\d)(8|16|24|32|64)(?!\d)", ac_lower):
        return None

    # s1bit / u2bit / pcm_s3 / pcm_u4 / 4bit などのパターンを検出
    m = re.search(r"(?:pcm[_\-\s]*)?([su])?[_\-\s]*([1-4])(?:[_\-\s]*bit)?", ac_lower)
    if not m:
        return None

    has_pcm_or_bit = ("pcm" in ac_lower) or ("bit" in ac_lower) or (m.group(1) is not None)
    if not has_pcm_or_bit:
        return None

    sign_prefix = m.group(1)
    bits = int(m.group(2))

    # 符号判定: "unsigned" またはプレフィックス "u" があれば False、それ以外は True (signed)
    if "unsigned" in ac_lower or sign_prefix == "u":
        is_signed = False
    elif "signed" in ac_lower or sign_prefix == "s":
        is_signed = True
    else:
        is_signed = True

    return bits, is_signed


def resolve_acodec(acodec: Optional[str], target_ext: str) -> tuple[Optional[str], Optional[tuple[int, bool]]]:
    if is_empty_param(acodec):
        if target_ext in ["raw", "wav"]:
            return "pcm_s16le", None
        return None, None
    if str(acodec).strip().lower() == "vn":
        return None, None

    ac_lower = str(acodec).lower().strip()
    low_bit_info = parse_low_bit_pcm(ac_lower)
    if low_bit_info is not None:
        _, is_signed = low_bit_info
        return ("pcm_s16le" if is_signed else "pcm_u8"), low_bit_info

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
        if "u8" in ac_lower or ("8" in ac_lower and "u" in ac_lower):
            return "pcm_u8", None
        elif "s8" in ac_lower:
            return "pcm_s8", None
        elif "8" in ac_lower:
            return "pcm_u8", None
        elif "u16" in ac_lower:
            return "pcm_u16le", None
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


def pack_codes_to_bytes(codes: np.ndarray, bits: int) -> bytes:
    """0 〜 (2^bits - 1) の整数コード列を 1〜4bit 単位でビットパッキングしてバイト列にする"""
    mask = (1 << bits) - 1
    c = (codes & mask).astype(np.uint8)

    if bits == 4:
        if len(c) % 2 != 0:
            c = np.append(c, 0)
        hi = (c[0::2].astype(np.uint16) << 4) & 0xF0
        lo = c[1::2].astype(np.uint16) & 0x0F
        return (hi | lo).astype(np.uint8).tobytes()

    elif bits == 2:
        pad = (-len(c)) % 4
        if pad:
            c = np.pad(c, (0, pad))
        b0 = (c[0::4].astype(np.uint16) << 6) & 0xC0
        b1 = (c[1::4].astype(np.uint16) << 4) & 0x30
        b2 = (c[2::4].astype(np.uint16) << 2) & 0x0C
        b3 = c[3::4].astype(np.uint16) & 0x03
        return (b0 | b1 | b2 | b3).astype(np.uint8).tobytes()

    elif bits == 1:
        return np.packbits(c, bitorder="big").tobytes()

    elif bits == 3:
        out = bytearray()
        bit_buf = 0
        bit_count = 0
        for val in c.tolist():
            bit_buf = (bit_buf << 3) | (int(val) & 0x07)
            bit_count += 3
            while bit_count >= 8:
                bit_count -= 8
                out.append((bit_buf >> bit_count) & 0xFF)
                bit_buf &= (1 << bit_count) - 1
        if bit_count > 0:
            out.append((bit_buf << (8 - bit_count)) & 0xFF)
        return bytes(out)

    return c.tobytes()


def process_low_bit_pcm(s16_bytes: bytes, bits: int, is_signed: bool, is_raw: bool) -> bytes:
    """
    s16le バイト列から 1〜4bit の signed / unsigned データを生成する。
      - is_raw=True:
          signed   -> 2の補数表現 (-2^(n-1) .. 2^(n-1)-1) を n-bit パッキング
          unsigned -> オフセットバイナリ (0 .. 2^n - 1) を n-bit パッキング
      - is_raw=False (WAV/AIFF等のコンテナ用):
          signed   -> s16le バイト列（[-32768, 32767] に再構成）
          unsigned -> u8 バイト列（[0, 255] に再構成、無音中心 128）
    """
    samples = np.frombuffer(s16_bytes, dtype="<i2")
    if samples.size == 0:
        return b""

    norm = np.clip(samples.astype(np.float32) / 32768.0, -1.0, 0.9999695)

    if is_signed:
        if bits == 1:
            # 1bit signed (2の補数): 負 -> -1 (bit=1), 0以上 -> 0 (bit=0)
            s_vals = np.where(norm < 0.0, -1, 0).astype(np.int8)
            if is_raw:
                codes = (s_vals & 0x01).astype(np.uint8)
                return pack_codes_to_bytes(codes, 1)
            reconstructed = np.where(s_vals < 0, -32768, 16384).astype("<i2")
            return reconstructed.tobytes()

        min_val = -(1 << (bits - 1))       # 2bit:-2, 3bit:-4, 4bit:-8
        max_val = (1 << (bits - 1)) - 1    # 2bit:+1, 3bit:+3, 4bit:+7
        scale = float(1 << (bits - 1))     # 2bit:2.0, 3bit:4.0, 4bit:8.0

        s_vals = np.clip(np.round(norm * scale), min_val, max_val).astype(np.int16)
        if is_raw:
            mask = (1 << bits) - 1
            codes = (s_vals & mask).astype(np.uint8)
            return pack_codes_to_bytes(codes, bits)

        reconstructed = np.clip(np.round((s_vals.astype(np.float32) / scale) * 32767.0), -32768, 32767).astype("<i2")
        return reconstructed.tobytes()

    else:
        # unsigned: 0 .. (2^bits - 1)
        levels = (1 << bits) - 1
        u01 = (norm + 1.0) * 0.5
        u_vals = np.clip(np.round(u01 * levels), 0, levels).astype(np.uint8)

        if is_raw:
            return pack_codes_to_bytes(u_vals, bits)

        # コンテナ(WAV等)用: 0..255 の u8 波形として出力
        reconstructed_u8 = np.clip(np.round((u_vals.astype(np.float32) / levels) * 255.0), 0, 255).astype(np.uint8)
        return reconstructed_u8.tobytes()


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

        real_acodec, low_bit_info = resolve_acodec(acodec, target_ext)

        # --- 1〜4bit PCM (Signed / Unsigned) 専用パイプライン ---
        if low_bit_info is not None:
            low_bits, is_signed = low_bit_info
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
            print(f"実行コマンド(1-4bit {'signed' if is_signed else 'unsigned'} 前処理): {' '.join(cmd)}")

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

            processed_bytes = process_low_bit_pcm(raw_s16, low_bits, is_signed=is_signed, is_raw=is_raw)

            if is_raw:
                with open(output_path, "wb") as f:
                    f.write(processed_bytes)
            else:
                quantized_raw_path = os.path.join(work_dir, "quantized_pcm.raw")
                with open(quantized_raw_path, "wb") as f:
                    f.write(processed_bytes)

                out_ext = target_ext if target_ext in ["wav", "aiff", "aif"] else "wav"
                output_filename = f"{base_name}.{out_ext}"
                output_path = os.path.join(work_dir, output_filename)

                if is_signed:
                    in_fmt = "s16le"
                    wrap_codec = "pcm_s16be" if out_ext in ["aiff", "aif"] else "pcm_s16le"
                else:
                    in_fmt = "u8"
                    wrap_codec = "pcm_s16be" if out_ext in ["aiff", "aif"] else "pcm_u8"

                wrap_cmd = [
                    "ffmpeg", "-y", "-threads", "1",
                    "-f", in_fmt, "-ar", sr_val, "-ac", ch_val,
                    "-i", quantized_raw_path,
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
                    "pcm_s8": "s8",
                    "pcm_u16le": "u16le",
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
