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

app = FastAPI(title="FFmpeg + NumPy 1-4bit Bit-Packed PCM Converter API")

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
    return {"status": "ok", "message": "FFmpeg + NumPy 1-4bit PCM Server is running"}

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
    if not acodec or acodec.lower() in ["none", "null", ""]:
        if target_ext == "raw":
            return "pcm_s16le", None
        return None, None
    if acodec.lower() == "vn":
        return None, None

    ac_lower = acodec.lower().strip()
    low_bits = parse_low_bit_pcm(ac_lower)
    if low_bits is not None:
        return "pcm_u8", low_bits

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
    elif ac_lower in ["amr_nb", "amr-nb"]:
        return "libopencore_amrnb", None
    elif ac_lower in ["amr_wb", "amr-wb"]:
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

    return acodec, None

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

def quantize_and_pack_low_bit(u8_bytes: bytes, bits: int, pack_bits: bool) -> bytes:
    """
    u8音声データを 1〜4bit に量子化する。
    pack_bits=True の場合、1バイトに複数サンプルを詰め込みサイズを 1/8〜1/2 に圧縮する。
    pack_bits=False の場合、WAV等での再生互換のため 8bit コンテナ内に量子化波形を保持する。
    """
    samples = np.frombuffer(u8_bytes, dtype=np.uint8)
    levels = (1 << bits) - 1  # 1bit:1, 2bit:3, 3bit:7, 4bit:15
    # 0..255 を 0..levels に均等量子化
    quantized = np.round((samples.astype(np.float32) / 255.0) * levels).astype(np.uint8)

    if not pack_bits:
        # 再生用コンテナ向けに 0..255 スケールへ戻す（ステップ数は 2^bits のまま）
        scaled = np.round((quantized.astype(np.float32) / levels) * 255.0).astype(np.uint8)
        return scaled.tobytes()

    # ビットパッキング（実際にファイルサイズを削減）
    if bits == 4:
        # 2サンプル -> 1バイト (上位4bit, 下位4bit)
        if len(quantized) % 2 != 0:
            quantized = np.append(quantized, 0)
        packed = (quantized[0::2] << 4) | (quantized[1::2] & 0x0F)
        return packed.astype(np.uint8).tobytes()

    elif bits == 2:
        # 4サンプル -> 1バイト
        pad = (-len(quantized)) % 4
        if pad:
            quantized = np.pad(quantized, (0, pad))
        packed = (
            (quantized[0::4] << 6)
            | ((quantized[1::4] & 0x03) << 4)
            | ((quantized[2::4] & 0x03) << 2)
            | (quantized[3::4] & 0x03)
        )
        return packed.astype(np.uint8).tobytes()

    elif bits == 1:
        # 8サンプル -> 1バイト (np.packbits)
        return np.packbits(quantized).tobytes()

    elif bits == 3:
        # 3bit単位で連続ビットストリームにパッキング（サイズ 3/8）
        out = bytearray()
        bit_buf = 0
        bit_count = 0
        for val in quantized.tolist():
            bit_buf = (bit_buf << 3) | (val & 0x07)
            bit_count += 3
            while bit_count >= 8:
                bit_count -= 8
                out.append((bit_buf >> bit_count) & 0xFF)
                bit_buf &= (1 << bit_count) - 1
        if bit_count > 0:
            out.append((bit_buf << (8 - bit_count)) & 0xFF)
        return bytes(out)

    return samples.tobytes()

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

        real_acodec, low_bits = resolve_acodec(acodec, target_ext)

        # --- 1〜4bit PCM 専用パイプライン（NumPy 量子化＋ビットパッキング） ---
        if low_bits is not None:
            temp_u8_path = os.path.join(work_dir, "temp_u8.raw")
            cmd = ["ffmpeg", "-y", "-threads", "1"]

            if start_time and start_time.lower() not in ["none", "null", ""]:
                cmd.extend(["-ss", str(start_time).strip()])

            cmd.extend(["-i", input_path])

            if end_time and end_time.lower() not in ["none", "null", ""]:
                cmd.extend(["-to", str(end_time).strip()])

            cmd.extend(["-vn", "-acodec", "pcm_u8"])

            # チャンネル数・サンプルレート（RAW時は互換性優先で未指定なら 1ch または 2ch / 44100Hz）
            ch_val = str(channels).strip() if (channels and channels.lower() not in ["none", "null", ""]) else "2"
            sr_val = str(sample_rate).strip() if (sample_rate and sample_rate.lower() not in ["none", "null", ""]) else "44100"
            cmd.extend(["-ac", ch_val, "-ar", sr_val])

            audio_filters = ["aresample=dither_method=none"]
            if volume and volume.lower() not in ["none", "null", ""]:
                vol_str = str(volume).strip()
                if not vol_str.lower().endswith("db"):
                    vol_str += "dB"
                audio_filters.append(f"volume={vol_str}")

            if speed and speed.lower() not in ["none", "null", ""]:
                try:
                    spd_val = float(str(speed).strip())
                    if spd_val > 0:
                        audio_filters.extend(build_atempo_filters(spd_val))
                except ValueError:
                    pass

            cmd.extend(["-af", ",".join(audio_filters), "-f", "u8", temp_u8_path])
            print(f"実行コマンド(1-4bit前処理): {' '.join(cmd)}")

            res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=300)
            if res.returncode != 0 or not os.path.exists(temp_u8_path):
                cleanup_dir(work_dir)
                raise HTTPException(status_code=500, detail=f"FFmpeg前処理エラー: {res.stderr[-1000:]}")

            with open(temp_u8_path, "rb") as f:
                raw_u8 = f.read()

            # RAW出力時は実際に1〜4bitにビットパッキングしてサイズを最小化
            processed_bytes = quantize_and_pack_low_bit(raw_u8, low_bits, pack_bits=is_raw)

            if is_raw:
                with open(output_path, "wb") as f:
                    f.write(processed_bytes)
            else:
                # WAV/AIFF等のコンテナ出力時は再生可能なヘッダを付与
                packed_u8_path = os.path.join(work_dir, "quantized_u8.raw")
                with open(packed_u8_path, "wb") as f:
                    f.write(processed_bytes)
                wrap_cmd = [
                    "ffmpeg", "-y", "-threads", "1",
                    "-f", "u8", "-ar", sr_val, "-ac", ch_val,
                    "-i", packed_u8_path,
                    "-acodec", "pcm_u8",
                    output_path
                ]
                wrap_res = subprocess.run(wrap_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=300)
                if wrap_res.returncode != 0 or not os.path.exists(output_path):
                    cleanup_dir(work_dir)
                    raise HTTPException(status_code=500, detail=f"FFmpegコンテナ出力エラー: {wrap_res.stderr[-1000:]}")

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

            if start_time and start_time.lower() not in ["none", "null", ""]:
                cmd.extend(["-ss", str(start_time).strip()])

            cmd.extend(["-i", input_path])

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

            if is_raw:
                cmd.append("-vn")
                ac_out = real_acodec or "pcm_s16le"
                cmd.extend(["-acodec", ac_out])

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

            result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=300)
            if result.returncode != 0 or not os.path.exists(output_path):
                error_msg = result.stderr.strip()
                print(f"FFmpegエラー詳細:\n{error_msg}")
                cleanup_dir(work_dir)
                raise HTTPException(status_code=500, detail=f"FFmpegエラー: {error_msg[-1000:]}")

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
