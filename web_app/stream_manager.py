"""
Manages per-camera capture threads.

Strategy:
  1. Quick TCP check on port 554 (2 s timeout).
  2. If port 554 open  → use RTSP via OpenCV.
  3. If port 554 closed → skip RTSP, go straight to
     Hikvision ISAPI HTTP snapshot polling (confirmed working).

     Snapshot URL: http://{ip}/ISAPI/Streaming/channels/{ch*100+1}/picture
     Auth: HTTP Digest  (Basic returns 401 — confirmed by diagnose.py)
"""
import cv2
import socket
import threading
import time
import numpy as np
from datetime import datetime
from pathlib import Path

import requests
from requests.auth import HTTPDigestAuth

from .config import (
    get_rtsp_url,
    NVR1_IP, NVR1_USER, NVR1_PASS,
    NVR2_IP, NVR2_USER, NVR2_PASS,
    DETECT_EVERY_N_FRAMES,
    VIOLATION_COOLDOWN,
)

HTTP_POLL_INTERVAL = 0.5
RTSP_TCP_TIMEOUT   = 2

DEFAULT_DETECT_CONFIG = {
    "helmet": True,
    "vest":   False,
    "mask":   False,
    "gloves": False,
    "fire":   False,
}


def _is_rtsp_reachable(ip: str) -> bool:
    try:
        s = socket.create_connection((ip, 554), timeout=RTSP_TCP_TIMEOUT)
        s.close()
        return True
    except OSError:
        return False


def _nvr_creds(nvr: int):
    return (NVR1_IP, NVR1_USER, NVR1_PASS) if nvr == 1 else (NVR2_IP, NVR2_USER, NVR2_PASS)


def _snapshot_url(ip: str, channel: int) -> str:
    return f"http://{ip}/ISAPI/Streaming/channels/{channel * 100 + 1}/picture"


# ---------------------------------------------------------------------------

class CameraStream:
    def __init__(self, camera: dict, detect: bool = False,
                 detect_config: dict | None = None):
        self.camera        = camera
        self.detect        = detect
        self.detect_config = dict(DEFAULT_DETECT_CONFIG)
        if detect_config:
            self.detect_config.update(detect_config)
        self._lock         = threading.Lock()
        self._frame: bytes | None = None
        self._violations: list    = []
        self.error: str | None    = None
        self.mode: str            = "starting"
        self.running              = False
        self._thread: threading.Thread | None = None
        # cooldown: {person_id: last_alert_timestamp}
        self._cooldown: dict[int, float] = {}

    def start(self):
        if self.running:
            return
        self.running = True
        self._thread = threading.Thread(
            target=self._loop, daemon=True,
            name=f"cam-{self.camera['id']}"
        )
        self._thread.start()

    def stop(self):
        self.running = False

    def _apply_cooldown(self, violations: list) -> list:
        """Filter violations that are within the cooldown window for the same person."""
        now     = time.time()
        allowed = []
        for v in violations:
            pid = v.get("person_id", -1)
            key = f"{pid}_{v.get('type','')}"
            last = self._cooldown.get(key, 0)
            if now - last >= VIOLATION_COOLDOWN:
                self._cooldown[key] = now
                allowed.append(v)
        return allowed

    # ------------------------------------------------------------------
    def _loop(self):
        ip = _nvr_creds(self.camera["nvr"])[0]
        if _is_rtsp_reachable(ip):
            self.mode = "rtsp"
            self._rtsp_loop()
            if self.running:
                self.mode = "http"
                self._http_loop()
        else:
            self.mode = "http"
            self._http_loop()

    # ------------------------------------------------------------------
    def _rtsp_loop(self):
        from .detector import process_frame

        url = get_rtsp_url(self.camera, substream=True)
        while self.running:
            cap = cv2.VideoCapture(url)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            if not cap.isOpened():
                self.error = "RTSP stream unavailable"
                cap.release()
                return
            self.error = None
            frame_n    = 0
            while self.running:
                ret, frame = cap.read()
                if not ret:
                    break
                frame_n += 1
                violations = []
                if self.detect and frame_n % DETECT_EVERY_N_FRAMES == 0:
                    try:
                        frame, violations = process_frame(
                            frame, self.camera["name"],
                            detect_config=self.detect_config,
                        )
                        ts = datetime.now().strftime("%H:%M:%S")
                        for v in violations:
                            v["timestamp"] = ts
                        violations = self._apply_cooldown(violations)
                    except Exception as exc:
                        self.error = f"Detection error: {exc}"
                ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 72])
                if ok:
                    with self._lock:
                        self._frame      = buf.tobytes()
                        self._violations = violations
            cap.release()
            if self.running:
                time.sleep(2)

    # ------------------------------------------------------------------
    def _http_loop(self):
        from .detector import process_frame

        ip, user, password = _nvr_creds(self.camera["nvr"])
        url     = _snapshot_url(ip, self.camera["channel"])
        session = requests.Session()
        session.auth    = HTTPDigestAuth(user, password)
        session.timeout = 6
        frame_n            = 0
        consecutive_errors = 0

        while self.running:
            try:
                resp = session.get(url, timeout=6)
                if resp.status_code != 200 or not resp.content:
                    raise ValueError(f"HTTP {resp.status_code}")
                img_arr = np.frombuffer(resp.content, dtype=np.uint8)
                frame   = cv2.imdecode(img_arr, cv2.IMREAD_COLOR)
                if frame is None:
                    raise ValueError("Failed to decode JPEG")
                frame_n           += 1
                consecutive_errors = 0
                self.error         = None
                violations         = []
                if self.detect and frame_n % DETECT_EVERY_N_FRAMES == 0:
                    try:
                        frame, violations = process_frame(
                            frame, self.camera["name"],
                            detect_config=self.detect_config,
                        )
                        ts = datetime.now().strftime("%H:%M:%S")
                        for v in violations:
                            v["timestamp"] = ts
                        violations = self._apply_cooldown(violations)
                    except Exception as exc:
                        self.error = f"Detection error: {exc}"
                ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 72])
                if ok:
                    with self._lock:
                        self._frame      = buf.tobytes()
                        self._violations = violations
            except Exception as exc:
                consecutive_errors += 1
                self.error = f"Snapshot error: {exc}"
                time.sleep(min(30, 2 ** min(consecutive_errors, 4)))
                continue
            time.sleep(HTTP_POLL_INTERVAL)

    # ------------------------------------------------------------------
    def get_jpeg(self) -> bytes | None:
        with self._lock:
            return self._frame

    def get_violations(self) -> list:
        with self._lock:
            return list(self._violations)


# ---------------------------------------------------------------------------
# Singleton manager
# ---------------------------------------------------------------------------

class StreamManager:
    def __init__(self):
        self._streams: dict[str, CameraStream] = {}
        self._lock  = threading.Lock()

    # ── stream lifecycle ──────────────────────────────────────────────────
    def start(self, camera: dict, detect: bool = False,
              detect_config: dict | None = None):
        cid = camera["id"]
        with self._lock:
            if cid in self._streams:
                s = self._streams[cid]
                s.detect = detect
                if detect_config:
                    s.detect_config.update(detect_config)
                return
            s = CameraStream(camera, detect=detect,
                             detect_config=detect_config)
            self._streams[cid] = s
            s.start()

    def stop(self, camera_id: str):
        with self._lock:
            s = self._streams.pop(camera_id, None)
        if s:
            s.stop()

    # ── detect config ─────────────────────────────────────────────────────
    def set_detect_config(self, camera_id: str, cfg: dict):
        with self._lock:
            s = self._streams.get(camera_id)
        if s:
            s.detect_config.update(cfg)
            if any(cfg.values()):
                s.detect = True

    def get_detect_config(self, camera_id: str) -> dict:
        with self._lock:
            s = self._streams.get(camera_id)
        if s:
            return dict(s.detect_config)
        return dict(DEFAULT_DETECT_CONFIG)

    # ── frame / violation access ──────────────────────────────────────────
    def get_jpeg(self, camera_id: str) -> bytes | None:
        with self._lock:
            s = self._streams.get(camera_id)
        return s.get_jpeg() if s else None

    def get_error(self, camera_id: str) -> str | None:
        with self._lock:
            s = self._streams.get(camera_id)
        return s.error if s else None

    def get_mode(self, camera_id: str) -> str:
        with self._lock:
            s = self._streams.get(camera_id)
        return s.mode if s else "inactive"

    def active_ids(self) -> list[str]:
        with self._lock:
            return list(self._streams.keys())

    def all_violations(self) -> list:
        with self._lock:
            streams = list(self._streams.values())
        out = []
        for s in streams:
            out.extend(s.get_violations())
        return out


stream_manager = StreamManager()
