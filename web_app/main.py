"""FastAPI application — PPE Detection Dashboard."""
import asyncio
import threading
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException, Depends
from fastapi import Request, Form
from fastapi.responses import StreamingResponse, HTMLResponse, Response, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.middleware.sessions import SessionMiddleware

from .config import ALL_CAMERAS, CAMERA_MAP, SESSION_SECRET, LOGIN_USER, LOGIN_PASS
from .stream_manager import stream_manager, DEFAULT_DETECT_CONFIG

# ---------------------------------------------------------------------------
app = FastAPI(title="PPE Detection")
app.add_middleware(SessionMiddleware, secret_key=SESSION_SECRET)

BASE_DIR   = Path(__file__).parent.parent
templates  = Jinja2Templates(directory=str(BASE_DIR / "templates"))

static_dir = BASE_DIR / "static"
static_dir.mkdir(exist_ok=True)
app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

# ---------------------------------------------------------------------------
# Auth helpers
# ---------------------------------------------------------------------------

def _is_logged_in(request: Request) -> bool:
    return request.session.get("user") == LOGIN_USER


def require_auth(request: Request):
    if not _is_logged_in(request):
        raise HTTPException(status_code=302, headers={"Location": "/login"})


# ---------------------------------------------------------------------------
# WebSocket alert broadcaster
# ---------------------------------------------------------------------------

class WSManager:
    def __init__(self):
        self._conns: list[WebSocket] = []

    async def connect(self, ws: WebSocket):
        await ws.accept()
        self._conns.append(ws)

    def disconnect(self, ws: WebSocket):
        self._conns.remove(ws)

    async def broadcast(self, payload: dict):
        dead = []
        for ws in self._conns:
            try:
                await ws.send_json(payload)
            except Exception:
                dead.append(ws)
        for ws in dead:
            if ws in self._conns:
                self._conns.remove(ws)


ws_manager = WSManager()


# ---------------------------------------------------------------------------
# Login / Logout routes
# ---------------------------------------------------------------------------

@app.get("/login", response_class=HTMLResponse)
async def login_page(request: Request):
    if _is_logged_in(request):
        return RedirectResponse("/", status_code=302)
    return templates.TemplateResponse("login.html", {"request": request, "error": None})


@app.post("/login", response_class=HTMLResponse)
async def login_submit(request: Request,
                       username: str = Form(...),
                       password: str = Form(...)):
    if username == LOGIN_USER and password == LOGIN_PASS:
        request.session["user"] = username
        return RedirectResponse("/", status_code=303)
    return templates.TemplateResponse("login.html", {
        "request": request,
        "error": "Invalid username or password."
    })


@app.get("/logout")
async def logout(request: Request):
    request.session.clear()
    response = RedirectResponse("/login", status_code=303)
    response.delete_cookie("session", path="/")
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
    return response


# ---------------------------------------------------------------------------
# Dashboard (protected)
# ---------------------------------------------------------------------------

@app.get("/", response_class=HTMLResponse)
async def dashboard(request: Request):
    if not _is_logged_in(request):
        return RedirectResponse("/login", status_code=302)
    resp = templates.TemplateResponse("index.html", {
        "request": request,
        "cameras": ALL_CAMERAS,
        "user":    request.session.get("user", ""),
    })
    resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
    return resp


# ---------------------------------------------------------------------------
# Camera API (all protected)
# ---------------------------------------------------------------------------

@app.get("/api/cameras")
async def list_cameras(request: Request):
    if not _is_logged_in(request):
        raise HTTPException(401)
    return ALL_CAMERAS


@app.post("/api/cameras/{camera_id}/start")
async def start_camera(camera_id: str, detect: bool = False, request: Request = None):
    if not _is_logged_in(request):
        raise HTTPException(401)
    camera = CAMERA_MAP.get(camera_id)
    if not camera:
        raise HTTPException(404, f"Camera '{camera_id}' not found")
    stream_manager.start(camera, detect=detect)
    return {"status": "started", "camera_id": camera_id, "detect": detect}


@app.post("/api/cameras/{camera_id}/stop")
async def stop_camera(camera_id: str, request: Request = None):
    if not _is_logged_in(request):
        raise HTTPException(401)
    stream_manager.stop(camera_id)
    return {"status": "stopped", "camera_id": camera_id}


@app.post("/api/cameras/{camera_id}/toggle_detect")
async def toggle_detect(camera_id: str, detect: bool = True, request: Request = None):
    if not _is_logged_in(request):
        raise HTTPException(401)
    with stream_manager._lock:
        s = stream_manager._streams.get(camera_id)
    if not s:
        raise HTTPException(404, "Stream not active — start it first")
    s.detect = detect
    return {"camera_id": camera_id, "detect": detect}


@app.get("/api/cameras/{camera_id}/status")
async def camera_status(camera_id: str, request: Request = None):
    if not _is_logged_in(request):
        raise HTTPException(401)
    err    = stream_manager.get_error(camera_id)
    active = camera_id in stream_manager.active_ids()
    mode   = stream_manager.get_mode(camera_id)
    return {"active": active, "mode": mode, "error": err}


@app.get("/api/cameras/{camera_id}/test")
async def test_camera(camera_id: str, request: Request = None):
    if not _is_logged_in(request):
        raise HTTPException(401)
    import cv2, anyio
    camera = CAMERA_MAP.get(camera_id)
    if not camera:
        raise HTTPException(404, "Camera not found")
    from .config import get_rtsp_url
    url = get_rtsp_url(camera, substream=True)
    url_display = url.split("@")[-1]

    def _try_connect():
        cap = cv2.VideoCapture(url)
        ok  = cap.isOpened()
        cap.release()
        return ok

    reachable = await anyio.to_thread.run_sync(_try_connect)
    return {"camera_id": camera_id, "name": camera["name"],
            "rtsp_host": url_display, "reachable": reachable}


# ---------------------------------------------------------------------------
# Detection config per camera
# ---------------------------------------------------------------------------

@app.get("/api/cameras/{camera_id}/detect_config")
async def get_detect_config(camera_id: str, request: Request = None):
    if not _is_logged_in(request):
        raise HTTPException(401)
    return stream_manager.get_detect_config(camera_id)


@app.post("/api/cameras/{camera_id}/detect_config")
async def set_detect_config(camera_id: str, request: Request):
    if not _is_logged_in(request):
        raise HTTPException(401)
    body = await request.json()
    cfg  = {k: bool(v) for k, v in body.items() if k in DEFAULT_DETECT_CONFIG}
    stream_manager.set_detect_config(camera_id, cfg)
    # If stream is active and detect_config changes, also ensure detect=True
    with stream_manager._lock:
        s = stream_manager._streams.get(camera_id)
    if s and any(cfg.values()):
        s.detect = True
    return {"camera_id": camera_id, "detect_config": stream_manager.get_detect_config(camera_id)}


# ---------------------------------------------------------------------------
# Stream / snapshot
# ---------------------------------------------------------------------------

@app.get("/stream/{camera_id}")
async def video_stream(camera_id: str, request: Request = None):
    if not _is_logged_in(request):
        raise HTTPException(401)
    camera = CAMERA_MAP.get(camera_id)
    if not camera:
        raise HTTPException(404, "Camera not found")
    if camera_id not in stream_manager.active_ids():
        stream_manager.start(camera, detect=False)

    async def _mjpeg_gen():
        while True:
            frame = stream_manager.get_jpeg(camera_id)
            if frame:
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"
                )
            await asyncio.sleep(0.033)

    return StreamingResponse(
        _mjpeg_gen(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.get("/api/violations")
async def get_violations(request: Request = None):
    if not _is_logged_in(request):
        raise HTTPException(401)
    return {
        "timestamp":  datetime.now().isoformat(),
        "violations": stream_manager.all_violations(),
    }


@app.websocket("/ws/alerts")
async def websocket_endpoint(ws: WebSocket):
    # WebSocket auth via query param token or skip (already dashboard-gated)
    await ws_manager.connect(ws)
    try:
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        ws_manager.disconnect(ws)


@app.get("/snapshot/{camera_id}")
async def snapshot(camera_id: str, request: Request = None):
    if not _is_logged_in(request):
        raise HTTPException(401)
    frame = stream_manager.get_jpeg(camera_id)
    if not frame:
        raise HTTPException(503, "No frame available yet")
    return Response(content=frame, media_type="image/jpeg",
                    headers={"Cache-Control": "no-store"})


# ---------------------------------------------------------------------------
# Startup: pre-warm ML models
# ---------------------------------------------------------------------------

def _prewarm_models():
    try:
        import numpy as np
        from .detector import _get_models, _get_ppe_model, _get_fire_model
        print("[startup] Pre-warming detection models…")
        person_model, helmet_model, _ = _get_models()
        dummy = np.zeros((64, 64, 3), dtype=np.uint8)
        person_model(dummy, verbose=False)
        helmet_model(dummy, verbose=False)
        # Optionally warm PPE / fire models if present
        ppe_m, _ = _get_ppe_model()
        if ppe_m:
            ppe_m(dummy, verbose=False)
            print("[startup] PPE full model ready.")
        fire_m, _ = _get_fire_model()
        if fire_m:
            fire_m(dummy, verbose=False)
            print("[startup] Fire model ready.")
        print("[startup] Models ready.")
    except Exception as e:
        print(f"[startup] Model pre-warm failed: {e}")


@app.on_event("startup")
async def _start_broadcaster():
    asyncio.create_task(_broadcaster())
    threading.Thread(target=_prewarm_models, daemon=True).start()


async def _broadcaster():
    while True:
        violations = stream_manager.all_violations()
        if violations:
            await ws_manager.broadcast({
                "type":       "alert",
                "violations": violations,
                "timestamp":  datetime.now().strftime("%H:%M:%S"),
            })
        await asyncio.sleep(2)
