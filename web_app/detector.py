"""
PPE detection — helmet, vest, mask, gloves, fire/smoke.

Models:
  - PERSON_MODEL_PATH   : YOLOv8s person detector (always loaded)
  - HELMET_MODEL_PATH   : specialist helmet model  (always loaded)
  - PPE_FULL_MODEL_PATH : multi-class PPE model    (optional — loaded if file exists)
  - FIRE_MODEL_PATH     : fire / smoke model       (optional — loaded if file exists)

Detection config dict (per camera, passed in):
  {
    "helmet": True,
    "vest":   False,
    "mask":   False,
    "gloves": False,
    "fire":   False,
  }
"""
import cv2
import numpy as np
from collections import deque
from pathlib import Path
from ultralytics import YOLO
from .config import (
    PERSON_MODEL_PATH, HELMET_MODEL_PATH, PPE_FULL_MODEL_PATH, FIRE_MODEL_PATH,
    PERSON_CONF, HELMET_CONF, PPE_CONF, FIRE_CONF, TEMPORAL_SMOOTH_LEN,
)

PERSON_CLASS_ID = 0

# ── keyword sets for class-name matching ──────────────────────────────────
HELMET_KEYWORDS    = {"helmet", "hardhat", "hard-hat", "hard hat"}
NO_HELMET_KEYWORDS = {"head", "no-helmet", "no helmet", "nohelmet", "no-hardhat", "no hardhat"}
VEST_KEYWORDS      = {"vest", "reflective", "safety-vest", "safetyvest"}
NO_VEST_KEYWORDS   = {"no-vest", "no vest", "novest", "without-vest"}
MASK_KEYWORDS      = {"mask", "face-mask", "facemask"}
NO_MASK_KEYWORDS   = {"no-mask", "no mask", "nomask", "without-mask"}
GLOVES_KEYWORDS    = {"gloves", "glove", "safety-gloves", "safetygloves"}
NO_GLOVES_KEYWORDS = {"no-gloves", "no gloves", "nogloves", "without-gloves"}
FIRE_KEYWORDS      = {"fire", "smoke", "flame", "flames"}

# ── lazy-loaded model singletons ──────────────────────────────────────────
_person_model  = None
_helmet_model  = None
_helmet_names  = None
_ppe_model     = None   # None = not yet tried; False = unavailable
_ppe_names     = None
_fire_model    = None   # None = not yet tried; False = unavailable
_fire_names    = None


def _get_models():
    global _person_model, _helmet_model, _helmet_names
    if _person_model is None:
        _person_model = YOLO(PERSON_MODEL_PATH)
    if _helmet_model is None:
        _helmet_model = YOLO(HELMET_MODEL_PATH)
        _helmet_names = _helmet_model.names
    return _person_model, _helmet_model, _helmet_names


def _get_ppe_model():
    global _ppe_model, _ppe_names
    if _ppe_model is None:
        if Path(PPE_FULL_MODEL_PATH).exists():
            try:
                _ppe_model = YOLO(PPE_FULL_MODEL_PATH)
                _ppe_names = _ppe_model.names
            except Exception as e:
                print(f"[detector] PPE full model load failed: {e}")
                _ppe_model = False
        else:
            _ppe_model = False
    return (_ppe_model, _ppe_names) if _ppe_model else (None, None)


def _get_fire_model():
    global _fire_model, _fire_names
    if _fire_model is None:
        if Path(FIRE_MODEL_PATH).exists():
            try:
                _fire_model = YOLO(FIRE_MODEL_PATH)
                _fire_names = _fire_model.names
            except Exception as e:
                print(f"[detector] Fire model load failed: {e}")
                _fire_model = False
        else:
            _fire_model = False
    return (_fire_model, _fire_names) if _fire_model else (None, None)


def ppe_model_available() -> bool:
    m, _ = _get_ppe_model()
    return m is not None


def fire_model_available() -> bool:
    m, _ = _get_fire_model()
    return m is not None


# ── temporal smoothing ────────────────────────────────────────────────────
_history: dict[str, dict[str, dict[int, deque]]] = {}
# key: camera → ppe_type → track_id → deque[bool|None]


def _smooth(camera: str, ppe_type: str, tid: int, current: bool | None) -> bool:
    if tid < 0:
        return current is True
    cam_hist  = _history.setdefault(camera, {})
    type_hist = cam_hist.setdefault(ppe_type, {})
    dq = type_hist.setdefault(tid, deque(maxlen=TEMPORAL_SMOOTH_LEN))
    dq.append(current)
    confirmed = sum(1 for d in dq if d is True)
    return confirmed >= (TEMPORAL_SMOOTH_LEN // 2 + 1)


# ── crops ─────────────────────────────────────────────────────────────────
def _head_crop(frame, x1, y1, x2, y2):
    h, w = frame.shape[:2]
    ph   = y2 - y1
    pw   = x2 - x1
    pad_x = int(pw * 0.15)
    pad_y = int(ph * 0.05)
    cx1 = max(0, x1 - pad_x)
    cy1 = max(0, y1 - pad_y)
    cx2 = min(w, x2 + pad_x)
    cy2 = min(h, y1 + int(ph * 0.50))
    if cx2 <= cx1 or cy2 <= cy1:
        return None
    return frame[cy1:cy2, cx1:cx2]


def _body_crop(frame, x1, y1, x2, y2):
    """Full person bbox crop for vest / gloves detection."""
    h, w = frame.shape[:2]
    cx1 = max(0, x1); cy1 = max(0, y1)
    cx2 = min(w, x2); cy2 = min(h, y2)
    if cx2 <= cx1 or cy2 <= cy1:
        return None
    return frame[cy1:cy2, cx1:cx2]


# ── helmet classification (existing model) ────────────────────────────────
def _classify_helmet(helmet_model, names, crop) -> bool | None:
    if crop is None or crop.size == 0:
        return None
    crop_r = cv2.resize(crop, (320, 320)) if min(crop.shape[:2]) < 64 else crop
    results = helmet_model(crop_r, imgsz=320, conf=HELMET_CONF, verbose=False)
    boxes   = results[0].boxes
    if boxes is None or len(boxes) == 0:
        return None
    best_conf, best_label = 0.0, None
    for box in boxes:
        c   = float(box.conf[0])
        lbl = names.get(int(box.cls[0]), "").lower()
        if c > best_conf:
            best_conf, best_label = c, lbl
    if best_label is None:
        return None
    if any(kw in best_label for kw in HELMET_KEYWORDS):
        return True
    if any(kw in best_label for kw in NO_HELMET_KEYWORDS):
        return False
    return None


# ── multi-class PPE classification ────────────────────────────────────────
def _classify_ppe(ppe_model, names, crop, pos_kws, neg_kws) -> bool | None:
    """Generic PPE presence check using a multi-class model and keyword sets."""
    if ppe_model is None or crop is None or crop.size == 0:
        return None
    crop_r = cv2.resize(crop, (320, 320)) if min(crop.shape[:2]) < 64 else crop
    results = ppe_model(crop_r, imgsz=320, conf=PPE_CONF, verbose=False)
    boxes   = results[0].boxes
    if boxes is None or len(boxes) == 0:
        return None
    best_conf, best_label = 0.0, None
    for box in boxes:
        c   = float(box.conf[0])
        lbl = names.get(int(box.cls[0]), "").lower()
        if c > best_conf:
            best_conf, best_label = c, lbl
    if best_label is None:
        return None
    if any(kw in best_label for kw in pos_kws):
        return True
    if any(kw in best_label for kw in neg_kws):
        return False
    return None


# ── fire / smoke detection (full frame) ───────────────────────────────────
def _detect_fire(fire_model, names, frame) -> bool:
    if fire_model is None:
        return False
    h, w = frame.shape[:2]
    results = fire_model(frame, imgsz=640, conf=FIRE_CONF, verbose=False)
    boxes   = results[0].boxes
    if boxes is None or len(boxes) == 0:
        return False
    for box in boxes:
        lbl = names.get(int(box.cls[0]), "").lower()
        if any(kw in lbl for kw in FIRE_KEYWORDS):
            return True
    return False


# ── drawing helpers ───────────────────────────────────────────────────────
def _id_color(tid: int):
    palette = [
        (34, 197, 94), (59, 130, 246), (168, 85, 247),
        (234, 179, 8),  (20, 184, 166), (249, 115, 22),
    ]
    return palette[tid % len(palette)] if tid >= 0 else (34, 197, 94)


def _label(frame, text, x, y, color, above=True):
    font, scale, thick = cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1
    (tw, th), _ = cv2.getTextSize(text, font, scale, thick)
    pad = 4
    if above:
        by1, by2, ty = y - th - pad * 2, y, y - pad
    else:
        by1, by2, ty = y, y + th + pad * 2, y + th + pad
    overlay = frame.copy()
    cv2.rectangle(overlay, (x, by1), (x + tw + pad * 2, by2), color, -1)
    cv2.addWeighted(overlay, 0.8, frame, 0.2, 0, frame)
    cv2.putText(frame, text, (x + pad, ty), font, scale, (255, 255, 255), thick, cv2.LINE_AA)


# ── main entry point ──────────────────────────────────────────────────────
def process_frame(frame, camera_name: str = "", detect_config: dict | None = None):
    """
    Run PPE detection on one frame.
    Returns (annotated_frame, violations_list).

    detect_config keys: helmet, vest, mask, gloves, fire  (all bool)
    """
    cfg = detect_config or {"helmet": True}
    person_model, helmet_model, helmet_names = _get_models()
    ppe_model,  ppe_names  = _get_ppe_model()
    fire_model, fire_names = _get_fire_model()

    violations = []
    h, w = frame.shape[:2]

    # ── fire / smoke detection (full frame) ──
    if cfg.get("fire") and fire_model:
        if _detect_fire(fire_model, fire_names, frame):
            violations.append({
                "person_id": -1,
                "camera":    camera_name,
                "type":      "fire",
                "label":     "Fire/Smoke",
            })
            # Draw fire warning overlay
            cv2.rectangle(frame, (0, 0), (w, h), (0, 0, 255), 6)
            cv2.putText(frame, "⚠ FIRE / SMOKE DETECTED", (10, h - 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2, cv2.LINE_AA)

    # ── person detection & per-person PPE checks ──
    results = person_model.track(
        frame, persist=True,
        classes=[PERSON_CLASS_ID],
        conf=PERSON_CONF,
        imgsz=640, verbose=False,
    )
    result = results[0]

    if result.boxes is None or len(result.boxes) == 0:
        _overlay_hud(frame, 0, 0, 0, camera_name, cfg)
        return frame, violations

    helmet_count = no_helmet_count = 0

    for box in result.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        conf = float(box.conf[0])
        tid  = int(box.id[0]) if box.id is not None else -1
        color = _id_color(tid)

        sub_labels = []
        person_viol_types = []

        # ── helmet check ──
        if cfg.get("helmet"):
            head_crop  = _head_crop(frame, x1, y1, x2, y2)
            raw        = _classify_helmet(helmet_model, helmet_names, head_crop)
            has_helmet = _smooth(camera_name, "helmet", tid, raw)
            if has_helmet:
                color = (34, 197, 94)
                sub_labels.append("Helmet ✓")
                helmet_count += 1
            else:
                color = (239, 68, 68)
                sub_labels.append("No Helmet")
                no_helmet_count += 1
                person_viol_types.append(("no_helmet", "No Helmet"))

        # ── vest check ──
        if cfg.get("vest"):
            body_crop = _body_crop(frame, x1, y1, x2, y2)
            raw       = _classify_ppe(ppe_model, ppe_names, body_crop, VEST_KEYWORDS, NO_VEST_KEYWORDS)
            has_vest  = _smooth(camera_name, "vest", tid, raw)
            if has_vest:
                sub_labels.append("Vest ✓")
            else:
                sub_labels.append("No Vest")
                person_viol_types.append(("no_vest", "No Vest"))

        # ── mask check ──
        if cfg.get("mask"):
            head_crop = _head_crop(frame, x1, y1, x2, y2)
            raw       = _classify_ppe(ppe_model, ppe_names, head_crop, MASK_KEYWORDS, NO_MASK_KEYWORDS)
            has_mask  = _smooth(camera_name, "mask", tid, raw)
            if has_mask:
                sub_labels.append("Mask ✓")
            else:
                sub_labels.append("No Mask")
                person_viol_types.append(("no_mask", "No Mask"))

        # ── gloves check ──
        if cfg.get("gloves"):
            body_crop  = _body_crop(frame, x1, y1, x2, y2)
            raw        = _classify_ppe(ppe_model, ppe_names, body_crop, GLOVES_KEYWORDS, NO_GLOVES_KEYWORDS)
            has_gloves = _smooth(camera_name, "gloves", tid, raw)
            if has_gloves:
                sub_labels.append("Gloves ✓")
            else:
                sub_labels.append("No Gloves")
                person_viol_types.append(("no_gloves", "No Gloves"))

        # If any violation, make box red
        if person_viol_types:
            color = (239, 68, 68)

        # Collect violations
        for vtype, vlabel in person_viol_types:
            violations.append({
                "person_id": tid,
                "camera":    camera_name,
                "type":      vtype,
                "label":     vlabel,
            })

        # Draw bounding box
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)

        top_lbl = f"ID {tid}  {conf:.0%}" if tid >= 0 else f"{conf:.0%}"
        _label(frame, top_lbl, x1, y1, color, above=True)

        # Stack sub-labels below the box
        for i, lbl in enumerate(sub_labels[:4]):   # max 4 lines
            _label(frame, lbl, x1, y2 + i * 20, color, above=False)

    _overlay_hud(frame, len(result.boxes), helmet_count, no_helmet_count, camera_name, cfg)
    return frame, violations


def _overlay_hud(frame, total, helmets, no_helmets, camera_name, cfg: dict):
    h, w = frame.shape[:2]
    bar = frame.copy()
    cv2.rectangle(bar, (0, 0), (w, 32), (0, 0, 0), -1)
    cv2.addWeighted(bar, 0.55, frame, 0.45, 0, frame)

    checks = [k for k, v in cfg.items() if v]
    check_str = "/".join(c.capitalize() for c in checks) if checks else "None"
    hud = (f"  {camera_name}   |   Persons: {total}   "
           f"Helmet✓: {helmets}   No Helmet: {no_helmets}   Checks: {check_str}")
    cv2.putText(frame, hud, (6, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
