from __future__ import annotations
import os, uuid, shutil, subprocess, threading, traceback, asyncio
from pathlib import Path
from typing import Any
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
from google import genai
import edge_tts

APP_DIR = Path(__file__).parent
DATA_DIR = Path(os.getenv("DATA_DIR", "/tmp/translat-khmer-studio"))
DATA_DIR.mkdir(parents=True, exist_ok=True)
MAX_MB = int(os.getenv("MAX_UPLOAD_MB", "1200"))
TEXT_MODEL = os.getenv("GEMINI_TEXT_MODEL", "gemini-2.5-flash")
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "small")
GEMINI_KEY = os.getenv("GEMINI_API_KEY", "")
app = FastAPI(title="TRANSLAT KHMER AI STUDIO PRO", version="2027.2.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
jobs: dict[str, dict[str, Any]] = {}
guard = threading.Lock()

class TranslateRequest(BaseModel):
    text: str
    source_lang: str = "auto"

def update_job(job_id: str, **values):
    with guard:
        if job_id in jobs:
            jobs[job_id].update(values)

def run(args: list[str]) -> str:
    p = subprocess.run(args, capture_output=True, text=True)
    if p.returncode:
        raise RuntimeError((p.stderr or p.stdout or "Command failed")[-2500:])
    return p.stdout.strip()

def have_ffmpeg() -> bool:
    return shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None

def duration(path: Path) -> float:
    return float(run(["ffprobe","-v","error","-show_entries","format=duration",
                      "-of","default=noprint_wrappers=1:nokey=1",str(path)]) or 0)

def translate_text(text: str, source: str) -> str:
    if not GEMINI_KEY:
        raise RuntimeError("Missing GEMINI_API_KEY. Add it in Render Environment.")
    client = genai.Client(api_key=GEMINI_KEY)
    names = {"zh":"Chinese","en":"English","th":"Thai","vi":"Vietnamese",
             "ja":"Japanese","ko":"Korean","auto":"detected source language"}
    prompt = (
        f"Translate this spoken {names.get(source, source)} into natural conversational Khmer. "
        "Preserve meaning, names, tone and all information. Do not summarize. "
        "Return only the Khmer translation.\n\n" + text
    )
    answer = client.models.generate_content(model=TEXT_MODEL, contents=prompt)
    result = (answer.text or "").strip()
    if not result:
        raise RuntimeError("Gemini returned an empty translation.")
    return result

def whisper_segments(audio: Path, lang: str):
    from faster_whisper import WhisperModel
    model = WhisperModel(WHISPER_MODEL, device="cpu", compute_type="int8")
    kwargs = {"vad_filter": True, "beam_size": 3}
    if lang != "auto":
        kwargs["language"] = lang
    segments, info = model.transcribe(str(audio), **kwargs)
    result = [(float(s.start), float(s.end), s.text.strip()) for s in segments if s.text.strip()]
    return result, (getattr(info, "language", None) or lang)

def srt_stamp(sec: float) -> str:
    ms = max(0, round(sec * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02}:{m:02}:{s:02},{ms:03}"

def escape_drawtext(value: str) -> str:
    return value.replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'").replace("%", "\\%").replace(",", "\\,")

async def make_tts(text: str, voice: str, out: Path):
    # Edge TTS Khmer voice availability is checked at runtime by the provider.
    voice_id = "km-KH-SreymomNeural" if voice == "female" else "km-KH-PisethNeural"
    await edge_tts.Communicate(text, voice_id).save(str(out))

def process_job(job_id: str, source: Path, chunk_minutes: int, source_lang: str,
                voice: str, blur_on: bool, blur_x: int, blur_y: int,
                blur_w: int, blur_h: int, blur_px: int, title: str, ticker: str):
    folder = source.parent
    try:
        if not have_ffmpeg():
            raise RuntimeError("FFmpeg/FFprobe are missing on the server.")
        total = duration(source)
        if total <= 0:
            raise RuntimeError("Cannot read video duration.")
        chunk_secs = max(60, min(3600, chunk_minutes * 60))
        count = int((total + chunk_secs - 1) // chunk_secs)
        rendered, subtitle_rows = [], []
        for index in range(count):
            start = index * chunk_secs
            length = min(chunk_secs, total - start)
            update_job(job_id, status="processing", progress=int(index/count*90),
                       message=f"Processing part {index+1} of {count}: extracting audio")
            clip = folder / f"clip_{index:04}.mp4"
            wav = folder / f"audio_{index:04}.wav"
            run(["ffmpeg","-y","-ss",str(start),"-i",str(source),"-t",str(length),
                 "-map","0:v:0","-map","0:a:0?","-c:v","libx264","-preset","ultrafast",
                 "-crf","25","-c:a","aac","-b:a","96k",str(clip)])
            run(["ffmpeg","-y","-i",str(clip),"-vn","-ac","1","-ar","16000",str(wav)])
            spoken, detected = whisper_segments(wav, source_lang)
            if not spoken:
                raise RuntimeError(f"No speech detected in part {index+1}.")
            # Build a time-aligned narration track by placing each translated utterance at its start time.
            narration_parts = []
            for n, (a, b, text) in enumerate(spoken):
                update_job(job_id, message=f"Part {index+1}/{count}: translating line {n+1}/{len(spoken)}")
                khmer = translate_text(text, detected if source_lang == "auto" else source_lang)
                subtitle_rows.append((start+a, start+b, khmer))
                speech = folder / f"tts_{index:04}_{n:04}.mp3"
                awaitable = make_tts(khmer, voice, speech)
                asyncio.run(awaitable)
                speech_len = duration(speech)
                delay_ms = max(0, int(a * 1000))
                narration_parts.append((speech, delay_ms, speech_len))
            # Create one delayed narration mix for this segment.
            inputs, filters = [], []
            for n, (speech, delay, speech_len) in enumerate(narration_parts):
                inputs += ["-i", str(speech)]
                filters.append(f"[{n+1}:a]adelay={delay}|{delay},volume=1.0[a{n}]")
            labels = "".join(f"[a{n}]" for n in range(len(narration_parts)))
            filters.append(f"{labels}amix=inputs={len(narration_parts)}:duration=longest:normalize=0,apad,atrim=0:{length}[dub]")
            filters.append("[0:a]volume=0.12[bg]")
            filters.append("[bg][dub]amix=inputs=2:duration=first:normalize=0[aout]")
            # A source without audio still gets a narration track.
            if not has_audio(clip):
                filters = [f"[{n+1}:a]adelay={delay}|{delay},volume=1.0[a{n}]" for n,(speech,delay,_) in enumerate(narration_parts)]
                filters.append(f"{labels}amix=inputs={len(narration_parts)}:duration=longest:normalize=0,apad,atrim=0:{length}[aout]")
            vf = []
            if blur_on:
                x=max(0,min(95,blur_x)); y=max(0,min(95,blur_y))
                w=max(3,min(100-x,blur_w)); h=max(3,min(100-y,blur_h))
                vf.append(f"split=2[base][tmp];[tmp]crop=iw*{w}/100:ih*{h}/100:iw*{x}/100:ih*{y}/100,boxblur={max(1,min(30,blur_px))}:2[patch];[base][patch]overlay=W*{x}/100:H*{y}/100")
            if title.strip():
                vf.append(f"drawtext=text='{escape_drawtext(title)}':fontcolor=white:fontsize=h*0.035:box=1:boxcolor=black@0.6:boxborderw=8:x=(w-text_w)/2:y=h*0.03")
            if ticker.strip():
                vf.append(f"drawtext=text='{escape_drawtext(ticker)}':fontcolor=white:fontsize=h*0.025:box=1:boxcolor=black@0.65:boxborderw=7:x=w-mod(t*90\\,w+text_w):y=h-text_h-h*0.02")
            filter_complex = ";".join(filters)
            if vf:
                filter_complex += ";" + "[0:v]" + ",".join(vf) + "[vout]"
            else:
                filter_complex += ";[0:v]null[vout]"
            output = folder / f"out_{index:04}.mp4"
            run(["ffmpeg","-y","-i",str(clip),*inputs,"-filter_complex",filter_complex,
                 "-map","[vout]","-map","[aout]","-c:v","libx264","-preset","veryfast",
                 "-crf","23","-c:a","aac","-b:a","160k","-t",str(length),str(output)])
            rendered.append(output)
        update_job(job_id, progress=94, message="Joining final video and writing subtitles")
        concat = folder / "concat.txt"
        concat.write_text("".join(f"file '{p.as_posix()}'\n" for p in rendered), encoding="utf-8")
        final_video = folder / "TRANSLAT_KHMER_2027.mp4"
        run(["ffmpeg","-y","-f","concat","-safe","0","-i",str(concat),"-c","copy",str(final_video)])
        srt = folder / "TRANSLAT_KHMER_2027.srt"
        srt.write_text("\n\n".join(f"{i}\n{srt_stamp(a)} --> {srt_stamp(b)}\n{t}"
                                  for i,(a,b,t) in enumerate(subtitle_rows,1)), encoding="utf-8")
        update_job(job_id, status="completed", progress=100, message="Completed",
                   video_url=f"/api/jobs/{job_id}/video",
                   subtitle_url=f"/api/jobs/{job_id}/subtitle")
    except Exception as exc:
        update_job(job_id, status="error", progress=0, message=str(exc),
                   debug=traceback.format_exc()[-1800:])

def has_audio(path: Path) -> bool:
    p = subprocess.run(["ffprobe","-v","error","-select_streams","a:0",
                        "-show_entries","stream=index","-of","csv=p=0",str(path)],
                       capture_output=True,text=True)
    return bool(p.stdout.strip())

@app.get("/")
def home():
    return FileResponse(APP_DIR / "index.html")

@app.get("/api/status")
def status():
    return {"ok": True, "version": app.version, "gemini_configured": bool(GEMINI_KEY),
            "ffmpeg": have_ffmpeg(), "text_model": TEXT_MODEL, "whisper_model": WHISPER_MODEL,
            "tts": "Edge TTS Khmer (provider voice availability checked at runtime)"}

@app.post("/api/translate")
def translate_endpoint(body: TranslateRequest):
    if not body.text.strip():
        raise HTTPException(400, "Please enter text.")
    try:
        return {"translation": translate_text(body.text, body.source_lang)}
    except Exception as exc:
        raise HTTPException(502, str(exc))

@app.post("/api/jobs")
async def create_job(video: UploadFile = File(...),
    chunk_minutes: int = Form(10), source_lang: str = Form("zh"),
    voice: str = Form("female"), blur_on: bool = Form(False),
    blur_x: int = Form(8), blur_y: int = Form(68), blur_w: int = Form(84),
    blur_h: int = Form(14), blur_px: int = Form(12),
    title: str = Form(""), ticker: str = Form("")):
    allowed = {".mp4",".mov",".mkv",".webm",".avi"}
    suffix = Path(video.filename or "").suffix.lower()
    if suffix not in allowed:
        raise HTTPException(400, "Supported formats: MP4, MOV, MKV, WEBM, AVI.")
    if not have_ffmpeg():
        raise HTTPException(503, "FFmpeg is not installed.")
    job_id = uuid.uuid4().hex[:12]
    folder = DATA_DIR / job_id
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / f"source{suffix}"
    size = 0
    try:
        with target.open("wb") as out:
            while True:
                block = await video.read(1024 * 1024)
                if not block:
                    break
                size += len(block)
                if size > MAX_MB * 1024 * 1024:
                    raise HTTPException(413, f"File exceeds {MAX_MB} MB limit.")
                out.write(block)
    except Exception:
        shutil.rmtree(folder, ignore_errors=True)
        raise
    with guard:
        jobs[job_id] = {"job_id":job_id,"status":"queued","progress":0,"message":"Upload complete"}
    thread = threading.Thread(target=process_job,
        args=(job_id,target,max(1,min(60,chunk_minutes)),source_lang,voice,blur_on,
              blur_x,blur_y,blur_w,blur_h,blur_px,title,ticker), daemon=True)
    thread.start()
    return {"job_id": job_id}

@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    with guard:
        item = jobs.get(job_id)
    if not item:
        raise HTTPException(404, "Job not found or server restarted.")
    return item

@app.get("/api/jobs/{job_id}/video")
def download_video(job_id: str):
    path = DATA_DIR / job_id / "TRANSLAT_KHMER_2027.mp4"
    if not path.exists():
        raise HTTPException(404, "Video is not ready.")
    return FileResponse(path, media_type="video/mp4", filename=path.name)

@app.get("/api/jobs/{job_id}/subtitle")
def download_subtitle(job_id: str):
    path = DATA_DIR / job_id / "TRANSLAT_KHMER_2027.srt"
    if not path.exists():
        raise HTTPException(404, "Subtitle is not ready.")
    return FileResponse(path, media_type="application/x-subrip", filename=path.name)
