# PPE Monitor — Safety Surveillance

A real-time PPE (Personal Protective Equipment) detection and monitoring system for industrial facilities. Streams live video from Hikvision NVR cameras, runs YOLOv8-based detection, and pushes violation alerts to a web dashboard.

---

## Features

- Live MJPEG streaming from up to 32 cameras (RTSP with HTTP snapshot fallback)
- YOLOv8 detection for helmets, safety vests, masks, gloves, and fire/smoke
- Real-time violation alerts via WebSocket
- Per-camera detection toggles
- Session-based login (single user)
- 60-second alert cooldown to prevent duplicate notifications
- Network diagnostic tool for NVR connectivity testing

---

## Tech Stack

- **Python 3.9+**
- FastAPI + Uvicorn (web server)
- Ultralytics YOLOv8 (object detection)
- OpenCV (video capture)
- Jinja2 (HTML templates)
- WebSockets (real-time alerts)

---

## Models

| File | Purpose |
|------|---------|
| `yolov8s.pt` | Person detection (auto-downloaded) |
| `helmet_model_cache/best.pt` | Custom helmet classifier |
| `ppe_model.pt` | Vest / mask / gloves (optional) |
| `fire_model.pt` | Fire & smoke detection (optional) |

Optional models are loaded only if the file exists.

---

## Installation

```bash
pip install -r requirements_web.txt
```

---

## Configuration

Set environment variables or edit `web_app/config.py` directly:

| Variable | Default | Description |
|----------|---------|-------------|
| `LOGIN_USER` | `admin` | Dashboard login username |
| `LOGIN_PASS` | `admin123` | Dashboard login password |
| `NVR1_IP` | — | IP address of NVR 1 |
| `NVR1_USER` | `admin` | NVR 1 username |
| `NVR1_PASS` | — | NVR 1 password |
| `NVR2_IP` | — | IP address of NVR 2 |
| `NVR2_USER` | `admin` | NVR 2 username |
| `NVR2_PASS` | — | NVR 2 password |

---

## Running

```bash
python run_server.py
```

Server starts on `http://localhost:8000`.

- Login: `http://localhost:8000/login`
- Dashboard: `http://localhost:8000/`

---

## Diagnostics

Test NVR network connectivity:

```bash
python diagnose.py
```

---

## Project Structure

```
├── run_server.py          # Entry point
├── diagnose.py            # NVR connectivity tester
├── web_app/
│   ├── main.py            # FastAPI routes
│   ├── config.py          # NVR & model configuration
│   ├── detector.py        # YOLOv8 detection logic
│   └── stream_manager.py  # Camera stream threads
├── templates/
│   ├── login.html         # Login page
│   └── index.html         # Dashboard UI
└── zones.json             # Zone configuration (reserved)
```
