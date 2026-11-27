from pathlib import Path
import os, re, json, uuid, shutil, subprocess
from concurrent.futures import ThreadPoolExecutor
from typing import Optional
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

ROOT=Path(__file__).resolve().parent
UPLOADS=ROOT/"uploads"; OUTPUTS=ROOT/"outputs"; WORK=ROOT/"work"
for p in (UPLOADS,OUTPUTS,WORK): p.mkdir(parents=True,exist_ok=True)
FRONTEND=ROOT.parent/"frontend"
app=FastAPI(title="ClipAI Viral Clipper API",version="1.0.0")
app.add_middleware(CORSMiddleware,allow_origins=["*"],allow_methods=["*"],allow_headers=["*"])

def tool(name): return shutil.which(name)
def valid_id(s): return bool(re.fullmatch(r"[a-f0-9]{32}",s or ""))
def run(cmd,timeout=900):
    return subprocess.run(cmd,capture_output=True,text=True,timeout=timeout)

@app.get("/",include_in_schema=False)
def home():
    f=FRONTEND/"index.html"
    if f.exists(): return FileResponse(f,media_type="text/html")
    raise HTTPException(404,"Frontend not found")
@app.get("/health")
def health():
    return {"status":"ok","service":"ClipAI Viral Clipper","ffmpeg":bool(tool("ffmpeg")),"yt_dlp":bool(tool("yt-dlp")),"ai_configured":bool(os.getenv("OPENAI_API_KEY"))}

class Analyze(BaseModel): url:str
class Clip(BaseModel): video_id:str; start:float; end:float; vertical:bool=True
class YClip(BaseModel): analysis_id:str; start:float; end:float; vertical:bool=True; subtitles:bool=True; smart_reframe:bool=False
class Auto(BaseModel): analysis_id:str; moment_indexes:list[int]=[]; vertical:bool=True; subtitles:bool=True; smart_reframe:bool=False; render_workers:int=2
class Reframe(BaseModel): video_id:str; start:float=0; end:Optional[float]=None; subtitles:bool=False; face_tracking:bool=True

def parse_vtt(path):
    cues=[]
    txt=path.read_text(errors="ignore")
    for block in re.split(r"\n\s*\n",txt):
        lines=block.splitlines(); t=next((x for x in lines if "-->" in x),None)
        if not t: continue
        try:
            a,b=t.split("-->",1)
            def sec(s):
                s=s.strip().split()[0].replace(",",".").split(":")
                return float(s[-1])+60*float(s[-2])+3600*float(s[-3]) if len(s)==3 else float(s[-1])+60*float(s[-2])
            start,end=sec(a),sec(b)
        except: continue
        text=" ".join(lines[lines.index(t)+1:]); text=re.sub(r"<[^>]+>","",text); text=re.sub(r"\s+"," ",text).strip()
        if text and end>start: cues.append({"start":start,"end":end,"text":text})
    return cues

HOOK={"but","however","secret","never","why","truth","actually","mistake","surprise","unbelievable","wait","imagine","because","finally","important","wrong","right","amazing","crazy","problem","solution","learn","lesson","prove","shocking","love","hate","fail","success"}
def moments(cues):
    chunks=[]; cur=[]; st=None; en=0
    for c in cues:
        if st is None: st=c["start"]
        cur.append(c); en=c["end"]
        if en-st>=40: chunks.append((st,en,cur)); cur=[]; st=None
    if cur:
        if chunks and en-chunks[-1][0]<18:
            old=chunks.pop(); chunks.append((old[0],en,old[2]+cur))
        else: chunks.append((st,en,cur))
    out=[]
    for a,b,chunk in chunks:
        text=" ".join(c["text"] for c in chunk); words=re.findall(r"\w+",text.lower())
        score=min(96,max(50,48+min(18,2*sum(w in HOOK for w in words))+min(12,2*(text.count("!")+text.count("?")))+min(10,len(set(words))/8)+min(8,len(words)/40)))
        out.append({"start":round(a,2),"end":round(b,2),"duration":round(b-a,2),"score":int(score),"label":"High engagement" if score>=82 else "Interesting moment" if score>=70 else "Good context","text":text[:500]})
    out.sort(key=lambda x:x["score"],reverse=True)
    return out[:5]

def metadata(m,title=""):
    text=(m.get("text") or "").strip()
    short=re.sub(r"\s+"," ",text)[:120].rstrip(" .,!?")
    return {"title":short[:65] or "Interesting moment","opening_hook":short[:90] or "Watch this moment","caption":short[:180],"hashtags":["#shorts","#viral","#clips"]}

def get_source(folder,url):
    src=next(iter(folder.glob("source_video.*")),None)
    if src: return src
    p=run(["yt-dlp","--no-warnings","-f","bv*+ba/b","--merge-output-format","mp4","-o",str(folder/"source_video.%(ext)s"),url])
    src=next(iter(folder.glob("source_video.*")),None)
    if p.returncode or not src: raise HTTPException(400,"Unable to download video. It may be private, restricted, or unavailable.")
    return src

def make_srt(folder,start,end,out):
    vtt=next(iter(folder.glob("*.vtt")),None)
    if not vtt: return None
    cues=parse_vtt(vtt); lines=[]
    def stamp(t):
        t=max(0,t); h=int(t//3600); m=int((t%3600)//60); s=int(t%60); ms=int((t-int(t))*1000)
        return f"{h:02}:{m:02}:{s:02},{ms:03}"
    for c in cues:
        a=max(start,c["start"]); b=min(end,c["end"])
        if b<=a: continue
        lines.append(f"{len(lines)+1}\n{stamp(a-start)} --> {stamp(b-start)}\n{c['text']}")
    if not lines: return None
    srt=out.with_suffix(".srt"); srt.write_text("\n\n".join(lines),encoding="utf-8"); return srt

def render(source,folder,start,end,out,vertical=True,subs=True):
    if not tool("ffmpeg"): raise HTTPException(503,"FFmpeg missing on server")
    vf="scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920" if vertical else "scale=1280:-2"
    if subs and folder:
        srt=make_srt(folder,start,end,out)
        if srt:
            path=str(srt.resolve()).replace("\\","/").replace(":","\\:").replace("'","\\'").replace(",","\\,")
            vf+=f",subtitles='{path}':force_style='FontName=Arial,FontSize=22,Outline=2,Shadow=1,MarginV=90'"
    cmd=["ffmpeg","-y","-ss",str(start),"-i",str(source),"-t",str(end-start),"-vf",vf,"-c:v","libx264","-preset","veryfast","-crf","23","-c:a","aac","-movflags","+faststart",str(out)]
    p=run(cmd)
    if p.returncode: raise HTTPException(500,"FFmpeg failed to render clip")

@app.post("/api/analyze-youtube")
def analyze(req:Analyze):
    url=req.url.strip()
    if not tool("yt-dlp"): raise HTTPException(503,"yt-dlp missing")
    if not re.match(r"^https?://(www\.)?(youtube\.com|youtu\.be)/",url): raise HTTPException(400,"Enter a valid YouTube URL")
    aid=uuid.uuid4().hex; folder=WORK/aid; folder.mkdir()
    meta=run(["yt-dlp","--no-warnings","--skip-download","--dump-single-json",url],timeout=180)
    if meta.returncode: raise HTTPException(400,"Could not read this YouTube video.")
    try: info=json.loads(meta.stdout)
    except: info={}
    (folder/"source.json").write_text(json.dumps({"url":url,"title":info.get("title","")}),encoding="utf8")
    subs=run(["yt-dlp","--no-warnings","--skip-download","--write-auto-subs","--write-subs","--sub-langs","en.*,hi.*","--sub-format","vtt","-o",str(folder/"%(id)s.%(ext)s"),url],timeout=180)
    vtt=next(iter(folder.glob("*.vtt")),None); cues=parse_vtt(vtt) if vtt else []
    if not cues: return {"video_id":aid,"title":info.get("title","YouTube video"),"duration":info.get("duration"),"thumbnail":info.get("thumbnail"),"moments":[],"caption_source":"none","message":"No English/Hindi captions found. Try a video with captions."}
    picks=moments(cues); (folder/"moments.json").write_text(json.dumps(picks),encoding="utf8")
    return {"video_id":aid,"title":info.get("title","YouTube video"),"duration":info.get("duration"),"thumbnail":info.get("thumbnail"),"caption_source":"YouTube captions","ranking_mode":"heuristic","moments":picks,"message":"Moments estimated from captions; viral performance is not guaranteed."}

@app.post("/api/upload")
async def upload(file:UploadFile=File(...)):
    ext=Path(file.filename or "video.mp4").suffix.lower()
    if ext not in {".mp4",".mov",".mkv",".webm",".avi"}: raise HTTPException(400,"Unsupported video format")
    vid=uuid.uuid4().hex; dest=UPLOADS/f"{vid}{ext}"
    with dest.open("wb") as f: shutil.copyfileobj(file.file,f)
    return {"video_id":vid,"filename":file.filename,"status":"uploaded"}

@app.post("/api/clip")
def clip(req:Clip):
    if not valid_id(req.video_id): raise HTTPException(400,"Invalid video ID")
    if req.start<0 or req.end<=req.start or req.end-req.start>180: raise HTTPException(400,"Clip duration must be 1–180 seconds")
    src=next(iter(UPLOADS.glob(req.video_id+".*")),None)
    if not src: raise HTTPException(404,"Uploaded video not found")
    cid=uuid.uuid4().hex; out=OUTPUTS/f"{cid}.mp4"; render(src,None,req.start,req.end,out,req.vertical,False)
    return {"clip_id":cid,"duration":req.end-req.start,"download_url":f"/api/download/{cid}"}

@app.post("/api/clip-youtube")
def clip_youtube(req:YClip):
    if not valid_id(req.analysis_id): raise HTTPException(400,"Invalid analysis ID")
    if req.start<0 or req.end<=req.start or req.end-req.start>180: raise HTTPException(400,"Clip duration must be 1–180 seconds")
    folder=WORK/req.analysis_id; source_json=folder/"source.json"
    if not source_json.exists(): raise HTTPException(404,"Analysis expired; analyze link again")
    url=json.loads(source_json.read_text())["url"]; src=get_source(folder,url)
    cid=uuid.uuid4().hex; out=OUTPUTS/f"{cid}.mp4"; render(src,folder,req.start,req.end,out,req.vertical,req.subtitles)
    return {"clip_id":cid,"duration":req.end-req.start,"download_url":f"/api/download/{cid}","tracking":"center crop"}

@app.post("/api/auto-clips")
def auto(req:Auto):
    if not valid_id(req.analysis_id): raise HTTPException(400,"Invalid analysis ID")
    folder=WORK/req.analysis_id; sj=folder/"source.json"; mj=folder/"moments.json"
    if not sj.exists() or not mj.exists(): raise HTTPException(404,"Analysis expired; analyze again")
    data=json.loads(sj.read_text()); picks=json.loads(mj.read_text())
    selected=req.moment_indexes or list(range(min(3,len(picks))))
    selected=[i for i in selected if isinstance(i,int) and 0<=i<len(picks)][:4]
    if not selected: raise HTTPException(400,"No moments selected")
    src=get_source(folder,data["url"])
    clips=[]
    for i in selected:
        m=picks[i]; cid=uuid.uuid4().hex; out=OUTPUTS/f"{cid}.mp4"
        render(src,folder,float(m["start"]),float(m["end"]),out,req.vertical,req.subtitles)
        clips.append({"rank":len(clips)+1,"clip_id":cid,"start":m["start"],"end":m["end"],"score":m.get("score"),"tracking":"center crop","metadata":metadata(m,data.get("title","")),"download_url":f"/api/download/{cid}"})
    return {"clips":clips,"count":len(clips),"render_workers":1,"failures":[],"mode":"sequential batch render"}

@app.post("/api/smart-reframe")
def reframe(req:Reframe):
    if not valid_id(req.video_id): raise HTTPException(400,"Invalid video ID")
    src=next(iter(UPLOADS.glob(req.video_id+".*")),None)
    if not src: raise HTTPException(404,"Uploaded source video not found")
    cid=uuid.uuid4().hex; out=OUTPUTS/f"{cid}.mp4"
    render(src,None,req.start,req.end or 180,out,True,False)
    return {"clip_id":cid,"download_url":f"/api/download/{cid}","tracking":"center crop fallback"}

@app.get("/api/download/{clip_id}")
def download(clip_id:str):
    if not valid_id(clip_id): raise HTTPException(400,"Invalid clip ID")
    path=OUTPUTS/f"{clip_id}.mp4"
    if not path.exists(): raise HTTPException(404,"Clip not found")
    return FileResponse(path,media_type="video/mp4",filename=f"clipai-{clip_id}.mp4")
