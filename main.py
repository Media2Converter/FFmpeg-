import os
import shutil
import subprocess
import tempfile
import uuid
from typing import Optional
from fastapi import FastAPI, File, Form, UploadFile, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

app = FastAPI(title="FFmpeg Advanced Converter API")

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
    return {"status": "ok", "message": "FFmpeg Advanced Server is running"}

@app.post("/convert")
async def convert_media(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    format: str = Form(...),
    # 既存のパラメータ
    vcodec: Optional[str] = Form(None),
    acodec: Optional[str] = Form(None),
    resolution: Optional[str] = Form(None),
    video_bitrate: Optional[str] = Form(None),
    audio_bitrate: Optional[str] = Form(None),
    fps: Optional[str] = Form(None),
    # 新規追加された詳細パラメータ
    pix_fmt: Optional[str] = Form(None),       # ピクセル形式 (例: yuv420p, yuv444p)
    aspect: Optional[str] = Form(None),        # 縦横比 (例: 16:9, 4:3)
    start_time: Optional[str] = Form(None),    # 開始時間 (例: 00:00:10, 5)
    end_time: Optional[str] = Form(None),      # 終了時間 (例: 00:01:30, 60)
    volume: Optional[str] = Form(None),        # 音量 (例: 1.5, 2.0, 80%)
    channels: Optional[str] = Form(None),      # チャンネル (例: 1 (モノラル), 2 (ステレオ))
    sample_rate: Optional[str] = Form(None),   # サンプルレート (例: 44100, 48000)
    speed: Optional[str] = Form(None)          # 再生速度 (例: 1.5, 0.5)
):
    target_ext = format.lower().strip().lstrip(".")
    
    print(f"--- 変換リクエスト受信 ---")
    print(f"ファイル: {file.filename} -> 形式: {target_ext}")
    print(f"コーデック: v={vcodec}, a={acodec}")
    print(f"詳細設定: pix={pix_fmt}, aspect={aspect}, ss={start_time}, to={end_time}, vol={volume}, ch={channels}, sr={sample_rate}, speed={speed}")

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

        # 入力ストリームの有無をチェック
        probe_cmd = [
            "ffprobe", "-v", "error",
            "-select_streams", "v:0",
            "-show_entries", "stream=codec_type",
            "-of", "default=noprint_wrappers=1:nokey=1",
            input_path
        ]
        probe_res = subprocess.run(probe_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        has_video_stream = bool(probe_res.stdout.strip())

        # FFmpegコマンドの組み立て
        cmd = ["ffmpeg", "-y", "-threads", "1"]

        # 開始時間（-ss）は入力ファイルの前に置くことで高速にシーク
        if start_time and start_time.lower() not in ["none", "null", ""]:
            cmd.extend(["-ss", str(start_time)])

        cmd.extend(["-i", input_path])

        # 終了時間（-to）の指定
        if end_time and end_time.lower() not in ["none", "null", ""]:
            cmd.extend(["-to", str(end_time)])

        # --- 映像フィルターおよび処理の構築 ---
        video_filters = []
        
        # 再生速度（ビデオ）: setpts フィルター
        if speed and speed.lower() not in ["none", "null", ""] and has_video_stream:
            try:
                spd_val = float(speed)
                if spd_val > 0:
                    video_filters.append(f"setpts=PTS/{spd_val}")
            except ValueError:
                pass

        if has_video_stream and vcodec and vcodec.lower() not in ["none", "null", "", "an"]:
            cmd.extend(["-vcodec", vcodec])

            # ピクセル形式の指定（指定がなければデフォルトで互換性の高い yuv420p を保証）
            if pix_fmt and pix_fmt.lower() not in ["none", "null", ""]:
                cmd.extend(["-pix_fmt", pix_fmt])
            else:
                if vcodec.lower() in ["libx264", "h264"]:
                    cmd.extend(["-pix_fmt", "yuv420p"])

            # 縦横比（aspect）の指定
            if aspect and aspect.lower() not in ["none", "null", ""]:
                cmd.extend(["-aspect", aspect])

            # 解像度の指定
            if resolution and resolution.lower() not in ["none", "null", ""]:
                cmd.extend(["-s", resolution])

            # フレームレートの指定
            if fps and fps.lower() not in ["none", "null", ""]:
                cmd.extend(["-r", str(fps)])

            # 動画ビットレート
            if video_bitrate and video_bitrate.lower() not in ["none", "null", ""]:
                cmd.extend(["-b:v", video_bitrate])
            else:
                cmd.extend(["-crf", "24"])

            # 映像フィルターの適用
            if video_filters:
                cmd.extend(["-vf", ",".join(video_filters)])

            if target_ext in ["mp4", "m4v", "mov"]:
                cmd.extend(["-movflags", "+faststart"])
        else:
            cmd.append("-vn")

        # --- 音声フィルターおよび処理の構築 ---
        audio_filters = []

        # 音量（volume）の指定
        if volume and volume.lower() not in ["none", "null", ""]:
            vol_str = str(volume).strip()
            if vol_str.endswith("%"):
                try:
                    v_pct = float(vol_str[:-1]) / 100.0
                    audio_filters.append(f"volume={v_pct}")
                except ValueError:
                    pass
            else:
                audio_filters.append(f"volume={vol_str}")

        # 再生速度（オーディオ）: atempo フィルター
        # ※atempoは0.5〜2.0の制限があるため、必要に応じてそのまま適用
        if speed and speed.lower() not in ["none", "null", ""]:
            try:
                spd_val = float(speed)
                if spd_val > 0:
                    audio_filters.append(f"atempo={spd_val}")
            except ValueError:
                pass

        if acodec and acodec.lower() not in ["none", "null", "", "vn"]:
            cmd.extend(["-acodec", acodec])
        else:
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
                cmd.extend(["-acodec", "aac"])

        # チャンネル数の指定
        if channels and channels.lower() not in ["none", "null", ""]:
            cmd.extend(["-ac", str(channels)])
        else:
            if target_ext not in ["amr_nb", "amr_wb", "3gp", "3g2"]:
                cmd.extend(["-ac", "2"])

        # サンプルレートの指定
        if sample_rate and sample_rate.lower() not in ["none", "null", ""]:
            cmd.extend(["-ar", str(sample_rate)])
        else:
            if target_ext == "amr_nb":
                cmd.extend(["-ar", "8000"])
            elif target_ext == "amr_wb":
                cmd.extend(["-ar", "16000"])
            else:
                cmd.extend(["-ar", "44100"])

        # 音声フィルターの結合適用 (-af)
        if audio_filters:
            cmd.extend(["-af", ",".join(audio_filters)])

        # 音声ビットレート
        if audio_bitrate and audio_bitrate.lower() not in ["none", "null", ""]:
            cmd.extend(["-b:a", audio_bitrate])
        else:
            if target_ext not in ["wav", "flac", "aiff", "raw"]:
                cmd.extend(["-b:a", "128k"])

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
