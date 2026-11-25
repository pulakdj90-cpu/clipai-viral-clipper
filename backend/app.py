from pathlib import Path
import shutil, subprocess, uuid, re, json, os, tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, HttpUrl

ROOT = Path(__file__).resolve().parent
UPLOADS, OUTPUTS, WORK = ROOT / "uploads", ROOT / "outputs", ROOT / "work"
for p in (UPLOADS, OUTPUTS, WORK): p.mkdir(exist_ok=True)
app = FastAPI(title="ClipAI Viral Clipper API", version="0.2.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

FRONTEND = ROOT.parent / "frontend"

@app.get("/", include_in_schema=False)
def serve_frontend():
    index = FRONTEND / "index.html"
    if index.exists():
        return FileResponse(index, media_type="text/html")
    raise HTTPException(status_code=404, detail="Frontend not found")

class AnalyzeRequest(BaseModel):
    url: str

class ClipRequest(BaseModel):
    video_id: str
    start: float
    end: float
    vertical: bool = True

class YouTubeClipRequest(BaseModel):
    analysis_id: str
    start: float
    end: float
    vertical: bool = True
    subtitles: bool = True
    smart_reframe: bool = False

class SmartReframeRequest(BaseModel):
    video_id: str
    start: float = 0
    end: Optional[float] = None
    subtitles: bool = True
    face_tracking: bool = True


def tool_exists(name: str) -> bool: return shutil.which(name) is not None

def safe_id(value: str) -> bool: return bool(re.fullmatch(r"[a-f0-9]{32}", value or ""))

def parse_vtt(path: Path):
    """Read WebVTT subtitle cues into timestamped text segments."""
    text = path.read_text(errors="ignore")
    blocks = re.split(r"\n\s*\n", text)
    cues=[]
    for block in blocks:
        lines=block.strip().splitlines()
        time_line=next((line for line in lines if "-->" in line), None)
        if not time_line: continue
        left,right=time_line.split("-->",1)
        def seconds(t):
            t=t.strip().split()[0].replace(",", ".")
            parts=t.split(":")
            if len(parts)==3: return int(parts[0])*3600+int(parts[1])*60+float(parts[2])
            if len(parts)==2: return int(parts[0])*60+float(parts[1])
            return float(parts[0])
        try: start,end=seconds(left),seconds(right)
        except Exception: continue
        caption=" ".join(lines[lines.index(time_line)+1:]).strip()
        caption=re.sub(r"<[^>]+>","",caption)
        caption=re.sub(r"\{[^}]*\}","",caption)
        caption=re.sub(r"\s+"," ",caption).strip()
        if caption: cues.append({"start":start,"end":end,"text":caption})
    return cues




def seconds_to_srt(value: float) -> str:
    value=max(0.0,float(value)); hours=int(value//3600); minutes=int((value%3600)//60); seconds=int(value%60); millis=int(round((value-int(value))*1000))
    if millis>=1000: seconds+=1; millis=0
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{millis:03d}"

def make_clip_srt(folder: Path, start: float, end: float, output: Path) -> Optional[Path]:
    """Convert available YouTube VTT cues overlapping a clip into clip-relative SRT."""
    subtitle=next(iter(folder.glob("*.vtt")),None)
    if not subtitle: return None
    cues=parse_vtt(subtitle); selected=[]
    for cue in cues:
        a=max(float(start),cue["start"]); b=min(float(end),cue["end"])
        if b<=a: continue
        text=re.sub(r"\s+"," ",cue["text"]).strip()
        if not text: continue
        selected.append((a-start,b-start,text))
    if not selected: return None
    srt=output.with_suffix(".srt")
    srt.write_text("\n\n".join(f"{i}\n{seconds_to_srt(a)} --> {seconds_to_srt(b)}\n{text}" for i,(a,b,text) in enumerate(selected,1)),encoding="utf-8")
    return srt

def subtitle_filter_path(path: Path) -> str:
    # Escape characters required by FFmpeg's subtitles filter on Windows/Linux.
    raw=str(path.resolve()).replace("\\","/")
    raw=raw.replace(":","\\:").replace("'","\\'").replace(",","\\,")
    return f"subtitles='{raw}':force_style='FontName=Arial,FontSize=22,Outline=2,Shadow=1,MarginV=90'"

def build_vf(folder: Path, start: float, end: float, output: Path, vertical: bool=True, subtitles: bool=True) -> str:
    vf="scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920" if vertical else "scale=1280:-2"
    if subtitles:
        srt=make_clip_srt(folder,start,end,output)
        if srt: vf += ","+subtitle_filter_path(srt)
    return vf

HOOK_WORDS={"but","however","secret","never","why","truth","actually","mistake","surprise","unbelievable","wait","imagine","because","finally","important","wrong","right","amazing","crazy","problem","solution","learn","lesson","prove","shocking","love","hate","fail","success"}

def score_moments(cues):
    if not cues: return []
    # Merge cues into windows of roughly 35-65 seconds; keep cue text and score explainable.
    windows=[]; current=[]; start=None; end=None
    for cue in cues:
        if start is None: start=cue["start"]
        current.append(cue); end=cue["end"]
        if end-start>=42:
            windows.append((start,end,current)); current=[]; start=None; end=None
    if current:
        if windows and end-windows[-1][0]<18:
            old=windows.pop(); windows.append((old[0],end,old[2]+current))
        else: windows.append((start,end,current))
    results=[]
    for a,b,chunk in windows:
        text=" ".join(x["text"] for x in chunk)
        words=re.findall(r"\b\w+\b",text.lower())
        unique=len(set(words)); count=len(words)
        hits=sum(1 for w in words if w in HOOK_WORDS)
        exclam=text.count("!")+text.count("?")
        score=48 + min(18, hits*2) + min(12,exclam*2) + min(10,unique/8) + min(8,count/40)
        score=max(50,min(96,int(score)))
        label="High engagement" if score>=82 else "Interesting moment" if score>=70 else "Good context"
        results.append({"start":round(max(0,a),2),"end":round(b,2),"duration":round(b-a,2),"score":score,"label":label,"text":text[:420]})
    results.sort(key=lambda x:x["score"],reverse=True)
    return results[:8]


def generate_hook_copy(moment, video_title=""):
    """Generate short-form metadata with optional OpenAI and a deterministic fallback."""
    transcript=(moment.get("text") or "").strip()
    fallback_text=re.sub(r"\s+", " ", transcript)
    fallback_text=fallback_text[:115].rstrip(" .,!?")
    fallback_title=(fallback_text[:68] + ("…" if len(fallback_text)>68 else "")) or "Interesting moment"
    fallback_hook=(fallback_text[:92] + ("…" if len(fallback_text)>92 else "")) or "Watch this moment"
    fallback_caption=(fallback_text[:180] + ("…" if len(fallback_text)>180 else ""))
    fallback={"title":fallback_title,"opening_hook":fallback_hook,"caption":fallback_caption,
              "hashtags":["#shorts","#viral","#clips"]}
    api_key=os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key or not transcript:
        return fallback
    try:
        from openai import OpenAI
        client=OpenAI(api_key=api_key)
        response=client.chat.completions.create(
            model=os.getenv("CLIPAI_AI_MODEL", "gpt-4o-mini"), temperature=0.5,
            response_format={"type":"json_object"},
            messages=[
                {"role":"system","content":"Create compelling but honest short-video metadata. Do not invent claims. Return JSON only with title (max 65 chars), opening_hook (max 90 chars), caption (max 180 chars), hashtags (array of 3-6 hashtags)."},
                {"role":"user","content":json.dumps({"video_title":video_title,"transcript":transcript[:1200]},ensure_ascii=False)}
            ])
        data=json.loads(response.choices[0].message.content or "{}")
        return {"title":str(data.get("title",fallback["title"]))[:65],
                "opening_hook":str(data.get("opening_hook",fallback["opening_hook"]))[:90],
                "caption":str(data.get("caption",fallback["caption"]))[:180],
                "hashtags":[str(h)[:40] for h in data.get("hashtags",fallback["hashtags"])[:6] if isinstance(h,str)]}
    except Exception as exc:
        print(f"ClipAI hook generation unavailable; using fallback: {type(exc).__name__}")
        return fallback

def ai_rank_moments(cues, heuristic_moments):
    """Use an LLM to rank transcript windows when OPENAI_API_KEY is configured.
    Keeps a heuristic fallback so the backend still works without credentials.
    """
    api_key=os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key or not heuristic_moments:
        return heuristic_moments, "heuristic"
    try:
        from openai import OpenAI
        client=OpenAI(api_key=api_key)
        payload=[{"id":i,"start":m["start"],"end":m["end"],"text":m["text"]} for i,m in enumerate(heuristic_moments)]
        response=client.chat.completions.create(
            model=os.getenv("CLIPAI_AI_MODEL", "gpt-4o-mini"),
            temperature=0.2,
            response_format={"type":"json_object"},
            messages=[
                {"role":"system","content":"You are an expert short-form video editor. Rank transcript windows for potential Shorts/Reels engagement. Favor moments with a clear hook, payoff, emotional/funny/surprising value, standalone context, and clean clip boundaries. Do not claim virality is guaranteed. Return JSON only: {moments:[{id,score,label,reason}]}. Score 0-100. Labels should be short (Hook, Funny, Emotional, Insight, Surprise, Story). Select and rank up to 5 distinct moments."},
                {"role":"user","content":json.dumps(payload,ensure_ascii=False)}
            ]
        )
        data=json.loads(response.choices[0].message.content or "{}")
        by_id={i:m for i,m in enumerate(heuristic_moments)}
        ranked=[]
        for item in data.get("moments",[]):
            try: idx=int(item.get("id")); base=by_id[idx]
            except (ValueError,TypeError,KeyError): continue
            m=dict(base)
            m["score"]=max(0,min(100,int(item.get("score",base["score"]))))
            m["label"]=str(item.get("label","AI pick"))[:30]
            m["reason"]=str(item.get("reason","AI transcript analysis"))[:220]
            ranked.append(m)
        if ranked:
            ranked.sort(key=lambda m:m["score"],reverse=True)
            return ranked[:5], "openai"
    except Exception as exc:
        # Avoid leaking API details; fallback scoring is still usable.
        print(f"ClipAI AI ranking unavailable; using heuristic scoring: {type(exc).__name__}")
    return heuristic_moments, "heuristic"

@app.get("/health")
def health(): return {"status":"ok","service":"ClipAI Viral Clipper","version":"0.2.0","ffmpeg":tool_exists("ffmpeg"),"yt_dlp":tool_exists("yt-dlp"),"ai_configured":bool(os.getenv("OPENAI_API_KEY"))}

@app.post("/api/upload")
async def upload_video(file: UploadFile = File(...)):
    suffix=Path(file.filename or "video.mp4").suffix.lower() or ".mp4"
    if suffix not in {".mp4",".mov",".mkv",".webm",".avi"}: raise HTTPException(400,"Unsupported video format")
    vid=uuid.uuid4().hex; path=UPLOADS/f"{vid}{suffix}"
    with path.open("wb") as out: shutil.copyfileobj(file.file,out)
    return {"video_id":vid,"filename":file.filename,"status":"uploaded"}


@app.post("/api/analyze-youtube")
def analyze_youtube(req: AnalyzeRequest):
    if not tool_exists("yt-dlp"): raise HTTPException(503,"yt-dlp is not installed on the backend")
    if not re.match(r"^https?://(www\.)?(youtube\.com|youtu\.be)/",req.url.strip()): raise HTTPException(400,"Please enter a valid YouTube URL")
    video_key=uuid.uuid4().hex; folder=WORK/video_key; folder.mkdir(exist_ok=True)
    (folder/"source.json").write_text(json.dumps({"url": req.url, "title": ""}), encoding="utf-8")
    # Metadata first; no full video download in this step.
    info_cmd=["yt-dlp","--no-warnings","--skip-download","--write-auto-subs","--write-subs","--sub-langs","en.*,hi.*","--sub-format","vtt","--convert-subs","vtt","--dump-single-json",req.url]
    proc=subprocess.run(info_cmd,capture_output=True,text=True,timeout=180)
    if proc.returncode!=0: raise HTTPException(400,"Could not read this YouTube video. It may be private, age-restricted, or unavailable.")
    try: info=json.loads(proc.stdout)
    except Exception: info={}
    (folder/"source.json").write_text(json.dumps({"url": req.url, "title": info.get("title", "")}), encoding="utf-8")
    # yt-dlp may save subtitle files alongside its JSON output; direct its output to working dir in next pass if needed.
    sub_cmd=["yt-dlp","--no-warnings","--skip-download","--write-auto-subs","--write-subs","--sub-langs","en.*,hi.*","--sub-format","vtt","-o",str(folder/"%(id)s.%(ext)s"),req.url]
    sub_proc=subprocess.run(sub_cmd,capture_output=True,text=True,timeout=180)
    subtitle=next(iter(folder.glob("*.vtt")),None)
    cues=parse_vtt(subtitle) if subtitle else []
    caption_source="YouTube captions"
    if not cues:
        # Caption fallback: extract audio then transcribe locally with faster-whisper.
        audio_path=folder/"transcription_audio.mp3"
        audio_cmd=["yt-dlp","--no-warnings","-f","ba","-x","--audio-format","mp3","--audio-quality","5","-o",str(audio_path),req.url]
        audio_proc=subprocess.run(audio_cmd,capture_output=True,text=True,timeout=900)
        if audio_proc.returncode==0 and audio_path.exists():
            try:
                from faster_whisper import WhisperModel
                model_name=os.getenv("CLIPAI_WHISPER_MODEL","base")
                model=WhisperModel(model_name,device="cpu",compute_type="int8")
                segments,meta=model.transcribe(str(audio_path),language=None,beam_size=3,vad_filter=True)
                cues=[]
                for seg in segments:
                    txt=(seg.text or "").strip()
                    if txt: cues.append({"start":float(seg.start),"end":float(seg.end),"text":txt})
                caption_source=f"Whisper speech transcription ({meta.language})" if cues else "none"
            except Exception as exc:
                print(f"ClipAI speech transcription unavailable: {type(exc).__name__}")
        if not cues:
            return {"video_id":video_key,"title":info.get("title","YouTube video"),"duration":info.get("duration"),"thumbnail":info.get("thumbnail"),"moments":[],"caption_source":"none","message":"No captions found and transcription could not be completed. Install faster-whisper and FFmpeg on the backend."}
    candidates=score_moments(cues)
    moments, ranking_mode=ai_rank_moments(cues, candidates)
    (folder/"moments.json").write_text(json.dumps(moments), encoding="utf-8")
    message=("AI-ranked moments generated. Viral performance is not guaranteed." if ranking_mode=="openai" else "Candidate moments ranked with a built-in heuristic. Add OPENAI_API_KEY on the backend to enable AI transcript ranking.")
    return {"video_id":video_key,"title":info.get("title","YouTube video"),"duration":info.get("duration"),"thumbnail":info.get("thumbnail"),"caption_source":caption_source,"ranking_mode":ranking_mode,"moments":moments,"message":message}


@app.post("/api/clip")
def create_clip(req: ClipRequest):
    vid=req.video_id
    if not safe_id(vid): raise HTTPException(400,"Invalid video ID")
    if req.start<0 or req.end<=req.start or req.end-req.start>180: raise HTTPException(400,"Clip duration must be between 1 and 180 seconds")
    if not tool_exists("ffmpeg"): raise HTTPException(503,"FFmpeg is not installed on the server")
    source=list(UPLOADS.glob(f"{vid}.*"))
    if not source: raise HTTPException(404,"Uploaded video not found. For YouTube analyzed clips, download support is being connected.")
    out_id=uuid.uuid4().hex; output=OUTPUTS/f"{out_id}.mp4"
    filters="scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920" if req.vertical else "scale=1280:-2"
    cmd=["ffmpeg","-y","-ss",str(req.start),"-i",str(source[0]),"-t",str(req.end-req.start),"-vf",filters,"-c:v","libx264","-preset","veryfast","-crf","23","-c:a","aac","-movflags","+faststart",str(output)]
    proc=subprocess.run(cmd,capture_output=True,text=True)
    if proc.returncode: raise HTTPException(500,"FFmpeg failed to create clip")
    return {"clip_id":out_id,"duration":req.end-req.start,"download_url":f"/api/download/{out_id}"}


@app.post("/api/clip-youtube")
def create_youtube_clip(req: YouTubeClipRequest):
    if not safe_id(req.analysis_id): raise HTTPException(400,"Invalid analysis ID")
    if req.start < 0 or req.end <= req.start or req.end-req.start > 180: raise HTTPException(400,"Clip duration must be between 1 and 180 seconds")
    if not tool_exists("ffmpeg") or not tool_exists("yt-dlp"): raise HTTPException(503,"Video processing tools are not installed on the server")
    folder=WORK/req.analysis_id; source_json=folder/"source.json"
    if not source_json.exists(): raise HTTPException(404,"Analysis session expired. Analyze the link again.")
    try: url=json.loads(source_json.read_text())["url"]
    except Exception: raise HTTPException(400,"Could not recover source video URL")
    source=next(iter(folder.glob("source_video.*")),None)
    if not source:
        download_cmd=["yt-dlp","--no-warnings","-f","bv*+ba/b","--merge-output-format","mp4","-o",str(folder/"source_video.%(ext)s"),url]
        proc=subprocess.run(download_cmd,capture_output=True,text=True,timeout=900)
        source=next(iter(folder.glob("source_video.*")),None)
        if proc.returncode!=0 or not source: raise HTTPException(400,"Could not download source. It may be restricted or unavailable; use a video you own or have permission to edit.")
    clip_id=uuid.uuid4().hex; output=OUTPUTS/f"{clip_id}.mp4"
    if req.smart_reframe:
        tracking=smart_face_reframe(source,req.start,req.end,output,req.subtitles)
    else:
        vf=build_vf(folder,req.start,req.end,output,req.vertical,req.subtitles)
        cmd=["ffmpeg","-y","-ss",str(req.start),"-i",str(source),"-t",str(req.end-req.start),"-vf",vf,"-c:v","libx264","-preset","veryfast","-crf","23","-c:a","aac","-movflags","+faststart",str(output)]
        proc=subprocess.run(cmd,capture_output=True,text=True)
        if proc.returncode: raise HTTPException(500,"FFmpeg failed to create clip")
        tracking={"tracking":"center crop"}
    return {"clip_id":clip_id,"duration":req.end-req.start,"download_url":f"/api/download/{clip_id}","tracking":tracking.get("tracking", "reframe") if isinstance(tracking,dict) else "reframe"}



class AutoClipsRequest(BaseModel):
    analysis_id: str
    moment_indexes: list[int] = []
    vertical: bool = True
    subtitles: bool = True
    smart_reframe: bool = False
    render_workers: int = 2

def create_ffmpeg_clip(source: Path, start: float, end: float, output: Path, vertical: bool = True, subtitles: bool = False, folder: Optional[Path] = None):
    if not tool_exists("ffmpeg"): raise HTTPException(503, "FFmpeg is not installed on the server")
    vf = build_vf(folder,start,end,output,vertical,subtitles) if folder else ("scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920" if vertical else "scale=1280:-2")
    cmd=["ffmpeg","-y","-ss",str(start),"-i",str(source),"-t",str(end-start),"-vf",vf,"-c:v","libx264","-preset","veryfast","-crf","23","-c:a","aac","-movflags","+faststart",str(output)]
    proc=subprocess.run(cmd,capture_output=True,text=True)
    if proc.returncode: raise HTTPException(500, "FFmpeg failed to create clip")


def smart_face_reframe(source: Path, start: float, end: Optional[float], output: Path, subtitles: bool = True):
    """Face-aware 9:16 reframing. OpenCV is optional; missing faces fall back to center crop."""
    if not tool_exists("ffmpeg"):
        raise HTTPException(503, "FFmpeg is not installed on the server")
    try:
        import cv2
    except ImportError:
        raise HTTPException(503, "Smart face tracking requires opencv-python-headless on the backend")
    duration = end-start if end is not None else None
    # Decode clip segment, detect faces and smooth a crop-center path.
    cap=cv2.VideoCapture(str(source))
    if not cap.isOpened(): raise HTTPException(400, "Could not open source video")
    fps=cap.get(cv2.CAP_PROP_FPS) or 25.0
    width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    if width<2 or height<2: raise HTTPException(400, "Invalid video dimensions")
    crop_w=min(width,int(height*9/16)); crop_h=height
    if crop_w<2: crop_w=width; crop_h=max(2,int(width*16/9))
    start_frame=max(0,int(start*fps)); stop_frame=int(end*fps) if end is not None else None
    cascade=cv2.CascadeClassifier(cv2.data.haarcascades+"haarcascade_frontalface_default.xml")
    cap=cv2.VideoCapture(str(source)); cap.set(cv2.CAP_PROP_POS_FRAMES,start_frame)
    centers=[]; frame_count=0; last_x=width/2
    while True:
        if stop_frame is not None and start_frame+frame_count>=stop_frame: break
        ok,frame=cap.read()
        if not ok: break
        gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
        faces=cascade.detectMultiScale(gray,scaleFactor=1.1,minNeighbors=5,minSize=(40,40))
        if len(faces):
            # Largest detected face is the current subject; avoid jitter with smoothing.
            x,y,w,h=max(faces,key=lambda f:f[2]*f[3]); target=x+w/2
            last_x=0.72*last_x+0.28*target
        centers.append(last_x); frame_count+=1
    cap.release()
    if frame_count==0: raise HTTPException(400, "No video frames were available in the requested range")
    # Render crops at original frame cadence; no face detection means centered crop.
    cap=cv2.VideoCapture(str(source)); cap.set(cv2.CAP_PROP_POS_FRAMES,start_frame)
    tmp_silent=WORK/(uuid.uuid4().hex+"_reframed.mp4")
    writer=cv2.VideoWriter(str(tmp_silent),cv2.VideoWriter_fourcc(*"mp4v"),fps,(crop_w,crop_h))
    for idx in range(frame_count):
        ok,frame=cap.read()
        if not ok: break
        cx=centers[min(idx,len(centers)-1)]
        left=max(0,min(width-crop_w,int(cx-crop_w/2)))
        cropped=frame[0:crop_h,left:left+crop_w]
        if cropped.shape[1]!=crop_w or cropped.shape[0]!=crop_h:
            cropped=cv2.resize(cropped,(crop_w,crop_h))
        writer.write(cropped)
    cap.release(); writer.release()
    # Make standard 1080x1920 output, remux audio from source, and burn clip-relative captions if available.
    vf="scale=1080:1920"
    # Uploaded-video smart reframing currently exports without captions; subtitle files
    # are available on YouTube-analysis sessions through the existing clipping endpoint.
    cmd=["ffmpeg","-y","-i",str(tmp_silent),"-ss",str(start),"-i",str(source),"-t",str(frame_count/fps),"-vf",vf,"-map","0:v:0","-map","1:a:0?","-c:v","libx264","-preset","veryfast","-crf","23","-c:a","aac","-movflags","+faststart",str(output)]
    proc=subprocess.run(cmd,capture_output=True,text=True)
    tmp_silent.unlink(missing_ok=True)
    if proc.returncode: raise HTTPException(500,"Smart reframe render failed")
    return {"frames":frame_count,"fps":fps,"tracking":"face-detected with smoothing; center fallback"}

@app.post("/api/smart-reframe")
def smart_reframe_endpoint(req: SmartReframeRequest):
    if not safe_id(req.video_id): raise HTTPException(400, "Invalid video ID")
    source=list(UPLOADS.glob(f"{req.video_id}.*"))
    if not source: raise HTTPException(404, "Uploaded source video not found")
    if req.start < 0 or (req.end is not None and req.end <= req.start):
        raise HTTPException(400, "Invalid clip range")
    if req.end is not None and req.end-req.start > 180:
        raise HTTPException(400, "Smart clips are limited to 180 seconds")
    cid=uuid.uuid4().hex; output=OUTPUTS/f"{cid}.mp4"
    details=smart_face_reframe(source[0],req.start,req.end,output,req.subtitles)
    return {"clip_id":cid,"download_url":f"/api/download/{cid}","tracking":details.get("tracking","face tracking"),"frames":details.get("frames"),"fps":details.get("fps")}

@app.post("/api/auto-clips")
def create_auto_clips(req: AutoClipsRequest):
    if not safe_id(req.analysis_id): raise HTTPException(400, "Invalid analysis ID")
    folder=WORK/req.analysis_id; source_json=folder/"source.json"
    moments_json=folder/"moments.json"
    if not source_json.exists() or not moments_json.exists(): raise HTTPException(404, "Analysis session expired. Analyze the YouTube link again.")
    try:
        url=json.loads(source_json.read_text())["url"]
        moments=json.loads(moments_json.read_text())
    except Exception: raise HTTPException(400, "Could not recover analysis data")
    selected=req.moment_indexes or list(range(min(3,len(moments))))
    selected=[i for i in selected if isinstance(i,int) and 0<=i<len(moments)][:5]
    if not selected: raise HTTPException(400, "No valid moments selected")
    if not tool_exists("ffmpeg") or not tool_exists("yt-dlp"): raise HTTPException(503, "FFmpeg and yt-dlp are required on the backend")
    source=next(iter(folder.glob("source_video.*")),None)
    if not source:
        cmd=["yt-dlp","--no-warnings","-f","bv*+ba/b","--merge-output-format","mp4","-o",str(folder/"source_video.%(ext)s"),url]
        proc=subprocess.run(cmd,capture_output=True,text=True,timeout=900)
        source=next(iter(folder.glob("source_video.*")),None)
        if proc.returncode!=0 or not source: raise HTTPException(400,"Unable to download source video. It may be unavailable or restricted; only clip videos you have permission to use.")
    title=json.loads(source_json.read_text()).get("title", "")
    def render_one(i):
        m=moments[i]; cid=uuid.uuid4().hex; output=OUTPUTS/f"{cid}.mp4"
        if req.smart_reframe:
            tracking=smart_face_reframe(source,float(m["start"]),float(m["end"]),output,req.subtitles)
        else:
            create_ffmpeg_clip(source,float(m["start"]),float(m["end"]),output,req.vertical,req.subtitles,folder)
            tracking={"tracking":"center crop"}
        metadata=generate_hook_copy(m,title)
        return {"rank":i+1,"clip_id":cid,"start":m["start"],"end":m["end"],"score":m.get("score"),"tracking":tracking.get("tracking"),"metadata":metadata,"download_url":f"/api/download/{cid}"}
    # Render clips concurrently with a small cap to avoid overwhelming server CPU/RAM.
    workers=max(1,min(int(req.render_workers or 1),3,len(selected)))
    clips=[]; failures=[]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures={pool.submit(render_one,i):i for i in selected}
        for future in as_completed(futures):
            index=futures[future]
            try: clips.append(future.result())
            except Exception as exc:
                failures.append({"moment_index":index,"error":type(exc).__name__})
    clips.sort(key=lambda c:c["rank"])
    if not clips: raise HTTPException(500,"Batch rendering failed for all selected moments")
    return {"clips":clips,"count":len(clips),"render_workers":workers,"failures":failures,"mode":"parallel batch render"}

@app.get("/api/download/{clip_id}")
def download_clip(clip_id:str):
    if not safe_id(clip_id): raise HTTPException(400,"Invalid clip ID")
    path=OUTPUTS/f"{clip_id}.mp4"
    if not path.exists(): raise HTTPException(404,"Clip not found")
    return FileResponse(path,media_type="video/mp4",filename=f"clipai-{clip_id}.mp4")
