import os
import urllib.parse
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).parent.parent

PERSON_MODEL_PATH     = str(BASE_DIR / "yolov8s.pt")
HELMET_MODEL_PATH     = str(BASE_DIR / "helmet_model_cache" / "best.pt")
PPE_FULL_MODEL_PATH   = str(BASE_DIR / "ppe_model.pt")   # optional multi-class PPE model
FIRE_MODEL_PATH       = str(BASE_DIR / "fire_model.pt")  # optional fire/smoke model

PERSON_CONF           = 0.30
HELMET_CONF           = 0.15
PPE_CONF              = 0.20
FIRE_CONF             = 0.30
DETECT_EVERY_N_FRAMES = 2
TEMPORAL_SMOOTH_LEN   = 4
VIOLATION_COOLDOWN    = 60   # seconds — don't re-alert same person within this window

# Login credentials (override via .env)
LOGIN_USER     = os.getenv("LOGIN_USER",     "admin")
LOGIN_PASS     = os.getenv("LOGIN_PASS",     "admin123")
SESSION_SECRET = os.getenv("SESSION_SECRET", "ppe-monitor-secret-change-me")

NVR1_IP   = os.getenv("NVR1_IP", "14.195.110.18")
NVR1_USER = os.getenv("NVR1_USER", "admin")
NVR1_PASS = os.getenv("NVR1_PASS", "")

NVR2_IP   = os.getenv("NVR2_IP", "103.154.239.110")
NVR2_USER = os.getenv("NVR2_USER", "admin")
NVR2_PASS = os.getenv("NVR2_PASS", "")


def _rtsp(ip: str, user: str, password: str, channel: int, substream: bool = True) -> str:
    """Build Hikvision RTSP URL.
    Correct format: /Streaming/Channels/{channel}01 (main) or {channel}02 (sub).
    e.g. channel 1 sub  → /Streaming/Channels/102
         channel 9 sub  → /Streaming/Channels/902
         channel 10 sub → /Streaming/Channels/1002
    """
    enc_pass = urllib.parse.quote(password, safe="")
    stream_type = "02" if substream else "01"
    return f"rtsp://{user}:{enc_pass}@{ip}:554/Streaming/Channels/{channel}{stream_type}"


# NVR 1 (32 cameras)
NVR1_CAMERAS = [
    {"id": "nvr1_ch01", "name": "Canteen",                "nvr": 1, "channel": 1},
    {"id": "nvr1_ch02", "name": "Gate No-1",              "nvr": 1, "channel": 2},
    {"id": "nvr1_ch03", "name": "Warehouse",              "nvr": 1, "channel": 3},
    {"id": "nvr1_ch04", "name": "DG Room",                "nvr": 1, "channel": 4},
    {"id": "nvr1_ch05", "name": "Reception",              "nvr": 1, "channel": 5},
    {"id": "nvr1_ch06", "name": "Gate No-3",              "nvr": 1, "channel": 6},
    {"id": "nvr1_ch07", "name": "Outside DG Room",        "nvr": 1, "channel": 7},
    {"id": "nvr1_ch08", "name": "Admin Gate Entry",       "nvr": 1, "channel": 8},
    {"id": "nvr1_ch09", "name": "Design",                 "nvr": 1, "channel": 9},
    {"id": "nvr1_ch10", "name": "Moulding 1",             "nvr": 1, "channel": 10},
    {"id": "nvr1_ch11", "name": "Store",                  "nvr": 1, "channel": 11},
    {"id": "nvr1_ch12", "name": "Molding",                "nvr": 1, "channel": 12},
    {"id": "nvr1_ch13", "name": "Glazing",                "nvr": 1, "channel": 13},
    {"id": "nvr1_ch14", "name": "Maintenance Office",     "nvr": 1, "channel": 14},
    {"id": "nvr1_ch15", "name": "Sleep House",            "nvr": 1, "channel": 15},
    {"id": "nvr1_ch16", "name": "Dryer Backside",         "nvr": 1, "channel": 16},
    {"id": "nvr1_ch17", "name": "Lab",                    "nvr": 1, "channel": 17},
    {"id": "nvr1_ch18", "name": "Product Testing",        "nvr": 1, "channel": 18},
    {"id": "nvr1_ch19", "name": "Kiln Pushing",           "nvr": 1, "channel": 19},
    {"id": "nvr1_ch20", "name": "Grinding Machine",       "nvr": 1, "channel": 20},
    {"id": "nvr1_ch21", "name": "Propane Yard",           "nvr": 1, "channel": 21},
    {"id": "nvr1_ch22", "name": "Classification Sorting", "nvr": 1, "channel": 22},
    {"id": "nvr1_ch23", "name": "Classification",         "nvr": 1, "channel": 23},
    {"id": "nvr1_ch24", "name": "Leakage Testing",        "nvr": 1, "channel": 24},
    {"id": "nvr1_ch25", "name": "Dryer",                  "nvr": 1, "channel": 25},
    {"id": "nvr1_ch26", "name": "Design New 1",           "nvr": 1, "channel": 26},
    {"id": "nvr1_ch27", "name": "H.T. Yard",              "nvr": 1, "channel": 27},
    {"id": "nvr1_ch28", "name": "Maintenance Back Side",  "nvr": 1, "channel": 28},
    {"id": "nvr1_ch29", "name": "Cenetan Casting",        "nvr": 1, "channel": 29},
    {"id": "nvr1_ch30", "name": "Single Piece Casting",   "nvr": 1, "channel": 30},
    {"id": "nvr1_ch31", "name": "Workshop",               "nvr": 1, "channel": 31},
    {"id": "nvr1_ch32", "name": "Scrap Yard",             "nvr": 1, "channel": 32},
]

# NVR 2 — add channels once you know the camera layout
NVR2_CAMERAS = []

ALL_CAMERAS = NVR1_CAMERAS + NVR2_CAMERAS
CAMERA_MAP  = {c["id"]: c for c in ALL_CAMERAS}


def get_rtsp_url(camera: dict, substream: bool = True) -> str:
    if camera["nvr"] == 1:
        return _rtsp(NVR1_IP, NVR1_USER, NVR1_PASS, camera["channel"], substream)
    return _rtsp(NVR2_IP, NVR2_USER, NVR2_PASS, camera["channel"], substream)
