from pathlib import Path
import os, re, json, uuid, shutil, subprocess, tempfile
from typing import Optional
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent
UPLOADS, OUTPUTS, WORK = ROOT / "uploads", ROOT / "outputs", ROOT / "work"
for folder in (UPLOADS, OUTPUTS, WORK):
    folder.mkdir(parents=True, exist_ok=True)
FRONTEND = ROOT.parent / "frontend"
app = FastAPI(title="ClipAI Viral Clipper API", version="1.1.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


def tool(name):
    return shutil.which(name)


def valid_id(value):
    return bool(re.fullmatch(r"[a-f0-9]{32}", value or ""))


def run(cmd, timeout=900):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        raise HTTPException(504, f"Command timed out after {timeout} seconds") from exc



def compact_error(result, limit=1200):
    raw = (result.stderr or result.stdout or "No diagnostic output").strip()
    raw = re.sub(r"\x1b\[[0-9;]*m", "", raw)
    return raw[-limit:]



def ytdlp_base():
    cmd = ["yt-dlp", "--no-warnings", "--ignore-errors", "--no-playlist", "--retries", "2", "--extractor-retries", "2"]
    cookie_file = os.getenv("YOUTUBE_COOKIES_FILE")
    if cookie_file and Path(cookie_file).exists():
        cmd += ["--cookies", cookie_file]
    cookie_browser = os.getenv("YOUTUBE_COOKIES_FROM_BROWSER")
    if cookie_browser:
        cmd += ["--cookies-from-browser", cookie_browser]
    return cmd


@app.get("/", include_in_schema=False)
def home():
    page = FRONTEND / "index.html"
    if page.exists():
        return FileResponse(page, media_type="text/html")
    raise HTTPException(404, "Frontend index.html not found")


@app.get("/health")
def health():
    return {"status": "ok", "service": "ClipAI Viral Clipper", "ffmpeg": bool(tool("ffmpeg")), "yt_dlp": bool(tool("yt-dlp")), "ai_configured": bool(os.getenv("OPENAI_API_KEY"))}


class Analyze(BaseModel):
    url: str
class Clip(BaseModel):
    video_id: str
    start: float
    end: float
    vertical: bool = True

class YClip(BaseModel):
    analysis_id: str
    start: float
    end: float
    vertical: bool = True
    subtitles: bool = True
    smart_reframe: bool = False

class Auto(BaseModel):
    analysis_id: str
    moment_indexes: list[int] = []
    vertical: bool = True
    subtitles: bool = True
    smart_reframe: bool = False
    render_workers: int = 1

class Reframe(BaseModel):
    video_id: str
    start: float = 0
    end: Optional[float] = None
    subtitles: bool = False
    face_tracking: bool = True


def parse_vtt(path):
    cues = []
    try:
        content = path.read_text(errors="ignore")
    except Exception:
        return cues
    for block in re.split(r"\n\s*\n", content):
        lines = block.splitlines()
        timing = next((line for line in lines if "-->" in line), None)
        if not timing:
            continue
        try:
            left, right = timing.split("-->", 1)
            def seconds(value):
                value = value.strip().split()[0].replace(",", ".")
                parts = value.split(":")
                return sum(float(p) * (60 ** i) for i, p in enumerate(reversed(parts)))
            start, end = seconds(left), seconds(right)
        except Exception:
            continue
        text = " ".join(lines[lines.index(timing) + 1:])
        text = re.sub(r"<[^>]+>", "", text)
        text = re.sub(r"\s+", " ", text).strip()
        if text and end > start:
            cues.append({"start": start, "end": end, "text": text})
    return cues


HOOK = {"but", "however", "secret", "never", "why", "truth", "actually", "mistake", "surprise", "unbelievable", "wait", "imagine", "because", "finally", "important", "wrong", "right", "amazing", "crazy", "problem", "solution", "learn", "lesson", "prove", "shocking", "love", "hate", "fail", "success"}

def moments(cues):
    chunks, current, start, end = [], [], None, 0
    for cue in cues:
        if start is None:
            start = cue["start"]
        current.append(cue)
        end = cue["end"]
        if end - start >= 40:
            chunks.append((start, end, current))
            current, start = [], None
    if current:
        if chunks and end - chunks[-1][0] < 18:
            old = chunks.pop()
            chunks.append((old[0], end, old[2] + current))
        else:
            chunks.append((start, end, current))
    ranked = []
    for a, b, chunk in chunks:
        text = " ".join(c["text"] for c in chunk)
        words = re.findall(r"\w+", text.lower())
        score = min(96, max(50, 48 + min(18, 2 * sum(w in HOOK for w in words)) + min(12, 2 * (text.count("!") + text.count("?"))) + min(10, len(set(words)) / 8) + min(8, len(words) / 40)))
        ranked.append({"start": round(a, 2), "end": round(b, 2), "duration": round(b-a, 2), "score": int(score), "label": "High engagement" if score >= 82 else "Interesting moment" if score >= 70 else "Good context", "text": text[:500]})
    ranked.sort(key=lambda item: item["score"], reverse=True)
    return ranked[:5]


def metadata(moment, title=""):
    text = (moment.get("text") or "").strip()
    short = re.sub(r"\s+", " ", text)[:120].rstrip(" .,!?")
    return {"title": short[:65] or "Interesting moment", "opening_hook": short[:90] or "Watch this moment", "caption": short[:180], "hashtags": ["#shorts", "#viral", "#clips"]}


def download_source(folder, url):
    source = next(iter(folder.glob("source_video.*")), None)
    if source:
        return source
    cmd = ytdlp_base() + ["-f", "bv*+ba/b", "--merge-output-format", "mp4", "-o", str(folder / "source_video.%(ext)s"), url]
    result = run(cmd, timeout=900)
    source = next(iter(folder.glob("source_video.*")), None)
    if result.returncode or not source:
        raise HTTPException(400, "Video download failed. YouTube may be blocking this server, the video may be restricted, or cookies may be needed. Diagnostic: " + compact_error(result))
    return source



def make_srt(folder, start, end, output):
    vtt = next(iter(folder.glob("*.vtt")), None)
    if not vtt:
        return None
    cues = parse_vtt(vtt)
    lines = []
    def stamp(value):
        value = max(0, value)
        hours, minutes = int(value // 3600), int((value % 3600) // 60)
        seconds = int(value % 60)
        milliseconds = int((value - int(value)) * 1000)
        return f"{hours:02}:{minutes:02}:{seconds:02},{milliseconds:03}"
    for cue in cues:
        a, b = max(start, cue["start"]), min(end, cue["end"])
        if b <= a:
            continue
        lines.append(f"{len(lines)+1}\n{stamp(a-start)} --> {stamp(b-start)}\n{cue['text']}")
    if not lines:
        return None
    srt = output.with_suffix(".srt")
    srt.write_text("\n\n".join(lines), encoding="utf-8")
    return srt



def render(source, folder, start, end, output, vertical=True, subtitles=True):
    if not tool("ffmpeg"):
        raise HTTPException(503, "FFmpeg missing on server")
    if end <= start:
        raise HTTPException(400, "Clip end time must be after start time")
    video_filter = "scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920" if vertical else "scale=1280:-2"
    if subtitles and folder:
        srt = make_srt(folder, start, end, output)
        if srt:
            path = str(srt.resolve()).replace("\\", "/").replace(":", "\\:").replace("'", "\\'").replace(",", "\\,")
            video_filter += f",subtitles='{path}':force_style='FontName=Arial,FontSize=22,Outline=2,Shadow=1,MarginV=90'"
    command = ["ffmpeg", "-y", "-ss", str(start), "-i", str(source), "-t", str(end-start), "-vf", video_filter, "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-c:a", "aac", "-movflags", "+faststart", str(output)]
    result = run(command)
    if result.returncode:
        raise HTTPException(500, "FFmpeg failed to render clip: " + compact_error(result))


@app.post("/api/analyze-youtube")
def analyze(req: Analyze):
    url = req.url.strip()
    if not tool("yt-dlp"):
        raise HTTPException(503, "yt-dlp is not installed")
    if not re.match(r"^https?://(www\.)?(youtube\.com|youtu\.be)/", url):
        raise HTTPException(400, "Enter a valid YouTube URL")
    analysis_id = uuid.uuid4().hex
    folder = WORK / analysis_id
    folder.mkdir(parents=True, exist_ok=True)
    meta_cmd = ytdlp_base() + ["--skip-download", "--dump-single-json", url]
    meta_result = run(meta_cmd, timeout=180)
    if meta_result.returncode:
        diagnostic = compact_error(meta_result)
        raise HTTPException(400, "YouTube metadata lookup failed. This may be a YouTube anti-bot/rate-limit block or a restricted video. Diagnostic: " + diagnostic)
    try:
        info = json.loads(meta_result.stdout)
    except Exception as exc:
        raise HTTPException(502, "yt-dlp returned unreadable metadata") from exc
    (folder / "source.json").write_text(json.dumps({"url": url, "title": info.get("title", "")}), encoding="utf-8")
    sub_cmd = ytdlp_base() + ["--skip-download", "--write-auto-subs", "--write-subs", "--sub-langs", "en.*,hi.*", "--sub-format", "vtt", "-o", str(folder / "%(id)s.%(ext)s",), url]
    sub_result = run(sub_cmd, timeout=180)
    vtt = next(iter(folder.glob("*.vtt")), None)
    cues = parse_vtt(vtt) if vtt else []
    if not cues:
        message = "No English/Hindi captions were found. " + (compact_error(sub_result, 600) if sub_result.returncode else "Try a video with captions enabled.")
        return {"video_id": analysis_id, "title": info.get("title", "YouTube video"), "duration": info.get("duration"), "thumbnail": info.get("thumbnail"), "moments": [], "caption_source": "none", "message": message}
    picks = moments(cues)
    (folder / "moments.json").write_text(json.dumps(picks), encoding="utf-8")
    return {"video_id": analysis_id, "title": info.get("title", "YouTube video"), "duration": info.get("duration"), "thumbnail": info.get("thumbnail"), "caption_source": "YouTube captions", "ranking_mode": "heuristic", "moments": picks, "message": "Moments are estimated from captions; viral performance is not guaranteed."}


@app.post("/api/upload")
async def upload(file: UploadFile = File(...)):
    extension = Path(file.filename or "video.mp4").suffix.lower()
    if extension not in {".mp4", ".mov", ".mkv", ".webm", ".avi"}:
        raise HTTPException(400, "Unsupported video format")
    video_id = uuid.uuid4().hex
    destination = UPLOADS / f"{video_id}{extension}"
    with destination.open("wb") as handle:
        shutil.copyfileobj(file.file, handle)
    return {"video_id": video_id, "filename": file.filename, "status": "uploaded"}


@app.post("/api/clip")
def clip(req: Clip):
    if not valid_id(req.video_id):
        raise HTTPException(400, "Invalid video ID")
    if req.start < 0 or req.end <= req.start or req.end-req.start > 180:
        raise HTTPException(400, "Clip duration must be 1–180 seconds")
    source = next(iter(UPLOADS.glob(req.video_id + ".*")), None)
    if not source:
        raise HTTPException(404, "Uploaded video not found")
    clip_id = uuid.uuid4().hex
    output = OUTPUTS / f"{clip_id}.mp4"
    render(source, None, req.start, req.end, output, req.vertical, False)
    return {"clip_id": clip_id, "duration": req.end-req.start, "download_url": f"/api/download/{clip_id}"}


@app.post("/api/clip-youtube")
def clip_youtube(req: YClip):
    if not valid_id(req.analysis_id):
        raise HTTPException(400, "Invalid analysis ID")
    if req.start < 0 or req.end <= req.start or req.end-req.start > 180:
        raise HTTPException(400, "Clip duration must be 1–180 seconds")
    folder = WORK / req.analysis_id
    source_json = folder / "source.json"
    if not source_json.exists():
        raise HTTPException(404, "Analysis expired; analyze the video link again")
    url = json.loads(source_json.read_text())["url"]
    source = download_source(folder, url)
    clip_id = uuid.uuid4().hex
    output = OUTPUTS / f"{clip_id}.mp4"
    render(source, folder, req.start, req.end, output, req.vertical, req.subtitles)
    return {"clip_id": clip_id, "duration": req.end-req.start, "download_url": f"/api/download/{clip_id}", "tracking": "center crop"}


@app.post("/api/auto-clips")
def auto_clips(req: Auto):
    if not valid_id(req.analysis_id):
        raise HTTPException(400, "Invalid analysis ID")
    folder = WORK / req.analysis_id
    source_file, moments_file = folder / "source.json", folder / "moments.json"
    if not source_file.exists() or not moments_file.exists():
        raise HTTPException(404, "Analysis expired; analyze again")
    data, picks = json.loads(source_file.read_text()), json.loads(moments_file.read_text())
    selected = req.moment_indexes or list(range(min(3, len(picks))))
    selected = [i for i in selected if isinstance(i, int) and 0 <= i < len(picks)][:4]
    if not selected:
        raise HTTPException(400, "No moments selected")
    source = download_source(folder, data["url"])
    clips = []
    for index in selected:
        moment = picks[index]
        clip_id = uuid.uuid4().hex
        output = OUTPUTS / f"{clip_id}.mp4"
        render(source, folder, float(moment["start"]), float(moment["end"]), output, req.vertical, req.subtitles)
        clips.append({"rank": len(clips)+1, "clip_id": clip_id, "start": moment["start"], "end": moment["end"], "score": moment.get("score"), "tracking": "center crop", "metadata": metadata(moment, data.get("title", "")), "download_url": f"/api/download/{clip_id}"})
    return {"clips": clips, "count": len(clips), "render_workers": 1, "failures": [], "mode": "sequential batch render"}


@app.post("/api/smart-reframe")
def reframe(req: Reframe):
    if not valid_id(req.video_id):
        raise HTTPException(400, "Invalid video ID")
    source = next(iter(UPLOADS.glob(req.video_id + ".*")), None)
    if not source:
        raise HTTPException(404, "Uploaded source video not found")
    clip_id = uuid.uuid4().hex
    output = OUTPUTS / f"{clip_id}.mp4"
    render(source, None, req.start, req.end or 180, output, True, False)
    return {"clip_id": clip_id, "download_url": f"/api/download/{clip_id}", "tracking": "center crop fallback"}


@app.get("/api/download/{clip_id}")
def download(clip_id: str):
    if not valid_id(clip_id):
        raise HTTPException(400, "Invalid clip ID")
    path = OUTPUTS / f"{clip_id}.mp4"
    if not path.exists():
        raise HTTPException(404, "Clip not found")
    return FileResponse(path, media_type="video/mp4", filename=f"clipai-{clip_id}.mp4")
