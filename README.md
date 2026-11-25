# ClipAI Viral Clipper

Prototype web app that analyzes YouTube captions or speech (Whisper fallback), ranks candidate short-video moments, creates vertical clips, and can reframe uploaded videos using face detection.


## Run locally (Windows)
1. Install Python 3.12+ and FFmpeg, and ensure `ffmpeg` is available in PATH.
2. Open Command Prompt in the project folder.
3. Run:
   ```bat
   cd backend
   py -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   uvicorn app:app --reload --host 127.0.0.1 --port 8000
   ```
4. Open http://127.0.0.1:8000

Optional: set `OPENAI_API_KEY` to enable AI ranking and AI-generated title/hook/caption metadata. Without a key, heuristic ranking and fallback copy remain available.


## Docker
Build from the project root:
```bash
docker build -t clipai-viral-clipper .
docker run --rm -p 8000:8000 -e OPENAI_API_KEY= clipai-viral-clipper
```
Then open http://localhost:8000.


## Deploy on Render (Blueprint)
1. Push this folder to a GitHub repository (include the root `render.yaml`).
2. In Render, select **New → Blueprint** and connect the repository.
3. Confirm the `clipai-viral-clipper` service and deploy.
4. Optionally set `OPENAI_API_KEY` in Render's Environment settings. `CLIPAI_AI_MODEL` is already configured in the Blueprint.
5. When deployment finishes, open the Render URL and check `/health`.

The service is configured to use Render's free instance plan. Free instances may sleep, have limited CPU/RAM, and use ephemeral storage. Video uploads, generated clips, and Whisper model files may be lost when the instance restarts; heavier transcription/render jobs may exceed free resource limits. For regular production usage, upgrade hosting and add persistent object storage plus file cleanup and job queueing.


## Runtime API
- `GET /health` – health status and optional dependency indicators.
- `POST /api/analyze-youtube` – caption analysis / Whisper fallback and moment ranking.
- `POST /api/auto-clips` – batch clip generation.
- `POST /api/upload` – upload a source video.
- `POST /api/smart-reframe` – face-aware vertical reframe of an uploaded source.
- `GET /api/download/{clip_id}` – retrieve generated output.


## Notes
- This is a prototype, not a guarantee of viral performance.
- YouTube access and downloading may be restricted by the platform, video settings, or applicable law. Only process videos you own or are authorized to edit.
- Docker image build could not be run in this environment because Docker CLI is not installed.
