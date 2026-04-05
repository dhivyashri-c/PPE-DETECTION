import cv2
import argparse
import numpy as np
from pathlib import Path
from ultralytics import YOLO
from huggingface_hub import hf_hub_download

PERSON_CLASS_ID = 0  # COCO class 0 = person

# Keywords used to classify helmet model outputs
HELMET_KEYWORDS    = {"helmet", "hardhat", "hard-hat", "hard hat", "vest"}
NO_HELMET_KEYWORDS = {"head", "no-helmet", "no helmet", "nohelmet", "no-hardhat", "no hardhat"}

# Default pre-trained HuggingFace model (no training needed)
HF_HELMET_MODEL = "keremberke/yolov8s-hard-hat-detection"


# ---------------------------------------------------------------------------
# Helmet detection helpers
# ---------------------------------------------------------------------------

def load_helmet_model(path: str | None):
    if path is None:
        local_path = Path("helmet_model_cache/best.pt")
        if not local_path.exists():
            print(f"Downloading pre-trained helmet model from HuggingFace: {HF_HELMET_MODEL}")
            local_path.parent.mkdir(exist_ok=True)
            downloaded = hf_hub_download(
                repo_id=HF_HELMET_MODEL,
                filename="best.pt",
                local_dir=str(local_path.parent),
            )
            print(f"Model cached at: {downloaded}")
        else:
            print(f"Using cached helmet model: {local_path}")
        model = YOLO(str(local_path))
    else:
        model = YOLO(path)

    names = model.names
    print(f"Helmet model loaded. Classes: {names}")
    return model, names


def extract_head_crop(frame, x1, y1, x2, y2):
    h_frame, w_frame = frame.shape[:2]
    head_y2 = y1 + int((y2 - y1) * 0.45)

    cx1 = max(0, x1)
    cy1 = max(0, y1)
    cx2 = min(w_frame, x2)
    cy2 = min(h_frame, head_y2)

    if cx2 <= cx1 or cy2 <= cy1:
        return None
    return frame[cy1:cy2, cx1:cx2]


def classify_helmet(helmet_model, names, crop, conf_threshold: float):
    if helmet_model is None or crop is None:
        return None

    results = helmet_model(crop, conf=conf_threshold, verbose=False)
    boxes = results[0].boxes
    if boxes is None or len(boxes) == 0:
        return None

    best_conf  = 0.0
    best_label = None
    for box in boxes:
        c   = float(box.conf[0])
        cls = int(box.cls[0])
        lbl = names.get(cls, "").lower()
        if c > best_conf:
            best_conf  = c
            best_label = lbl

    if best_label is None:
        return None
    if any(kw in best_label for kw in HELMET_KEYWORDS):
        return True
    if any(kw in best_label for kw in NO_HELMET_KEYWORDS):
        return False
    return None


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------

def draw_tracks(frame, result, helmet_model, helmet_names, helmet_conf: float):
    if result.boxes is None:
        return frame, 0, 0, []

    helmet_count    = 0
    no_helmet_count = 0
    no_helmet_ids   = []  # track IDs without helmets in this frame

    for box in result.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        conf = float(box.conf[0])
        tid  = int(box.id[0]) if box.id is not None else -1

        crop       = extract_head_crop(frame, x1, y1, x2, y2)
        has_helmet = classify_helmet(helmet_model, helmet_names, crop, helmet_conf)

        if has_helmet is True:
            box_color    = (0, 200, 0)
            helmet_label = "Helmet"
            helmet_count += 1
        elif has_helmet is False:
            box_color    = (0, 0, 220)
            helmet_label = "No Helmet"
            no_helmet_count += 1
            no_helmet_ids.append(tid)
        else:
            box_color    = id_to_color(tid)
            helmet_label = None

        cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)

        top_label = f"ID {tid}  {conf:.2f}" if tid != -1 else f"person {conf:.2f}"
        put_label(frame, top_label, x1, y1, box_color, above=True)

        if helmet_label:
            put_label(frame, helmet_label, x1, y2, box_color, above=False)

    total = len(result.boxes)
    cv2.putText(frame, f"Persons: {total}", (12, 36),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
    if helmet_model is not None:
        cv2.putText(frame, f"Helmet: {helmet_count}", (12, 68),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 200, 0), 2)
        cv2.putText(frame, f"No Helmet: {no_helmet_count}", (12, 100),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 220), 2)

    return frame, helmet_count, no_helmet_count, no_helmet_ids


def put_label(frame, text: str, x: int, y: int, color, above: bool):
    font       = cv2.FONT_HERSHEY_SIMPLEX
    scale      = 0.6
    thickness  = 2
    (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
    pad = 4
    if above:
        bg_y1, bg_y2 = y - th - pad * 2, y
        ty = y - pad
    else:
        bg_y1, bg_y2 = y, y + th + pad * 2
        ty = y + th + pad

    cv2.rectangle(frame, (x, bg_y1), (x + tw + pad * 2, bg_y2), color, -1)
    cv2.putText(frame, text, (x + pad, ty), font, scale, (255, 255, 255), thickness)


def id_to_color(tid: int):
    if tid < 0:
        return (0, 255, 0)
    palette = [
        (255, 56,  56),  (255, 157,  51), (255, 255,  51),
        (51,  255, 255), (51,  153, 255), (153,  51, 255),
        (255,  51, 153), (51,  255, 153), (255, 102,   0),
        (0,   204, 204),
    ]
    return palette[tid % len(palette)]


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def process_video(input_path: str, output_path: str,
                  model_name: str, conf: float,
                  helmet_model_path: str | None, helmet_conf: float):

    person_model               = YOLO(model_name)
    helmet_model, helmet_names = load_helmet_model(helmet_model_path)

    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {input_path}")

    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps    = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out    = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    print(f"\nProcessing: {input_path}")
    print(f"  {total} frames  ({width}x{height} @ {fps:.1f} fps)")
    print(f"  Output  : {output_path}")

    # Report file next to output video
    report_path = str(Path(output_path).with_suffix(".txt"))
    report_lines = [
        f"Video   : {input_path}",
        f"Output  : {output_path}",
        f"Frames  : {total}",
        "",
        f"{'Frame':<8} {'Time':>8}  No-Helmet Track IDs",
        "-" * 50,
    ]

    total_no_helmet_frames = 0
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = person_model.track(
            frame,
            persist=True,
            classes=[PERSON_CLASS_ID],
            conf=conf,
            verbose=False,
        )

        annotated, h_cnt, nh_cnt, nh_ids = draw_tracks(
            frame, results[0], helmet_model, helmet_names, helmet_conf
        )
        out.write(annotated)

        # --- Console + report output for no-helmet detections ---
        if nh_cnt > 0:
            timestamp = frame_idx / fps
            mins = int(timestamp // 60)
            secs = timestamp % 60
            time_str = f"{mins:02d}:{secs:05.2f}"
            ids_str  = ", ".join(str(i) for i in nh_ids)
            msg = f"  [NO HELMET] Frame {frame_idx:>5}  {time_str}  Person ID(s): {ids_str}"
            print(msg)
            report_lines.append(f"{frame_idx:<8} {time_str:>8}  {ids_str}")
            total_no_helmet_frames += 1

        frame_idx += 1
        if frame_idx % 30 == 0:
            print(f"  Frame {frame_idx}/{total}")

    cap.release()
    out.release()

    summary = (
        f"\n{'='*50}\n"
        f"SUMMARY for {Path(input_path).name}\n"
        f"  Total frames processed : {frame_idx}\n"
        f"  Frames with NO HELMET  : {total_no_helmet_frames}\n"
        f"  Output saved to        : {output_path}\n"
        f"  Report saved to        : {report_path}\n"
        f"{'='*50}"
    )
    print(summary)

    report_lines += [
        "",
        f"Total frames processed : {frame_idx}",
        f"Frames with NO HELMET  : {total_no_helmet_frames}",
    ]
    with open(report_path, "w") as f:
        f.write("\n".join(report_lines))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".wmv", ".flv", ".webm"}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Human detection & tracking + helmet detection with YOLOv8"
    )
    parser.add_argument(
        "input",
        help="Path to a single video file OR a folder containing videos",
    )
    parser.add_argument(
        "-o", "--output-dir", default=None,
        help="Directory for output video(s) (default: same folder as input)",
    )
    parser.add_argument(
        "-m", "--model", default="yolov8n.pt",
        choices=["yolov8n.pt", "yolov8s.pt", "yolov8m.pt", "yolov8l.pt", "yolov8x.pt"],
        help="YOLOv8 person model (default: yolov8n.pt)",
    )
    parser.add_argument("-c", "--conf", type=float, default=0.4,
                        help="Person detection confidence (default: 0.4)")
    parser.add_argument("--helmet-model", default=None,
                        help="Path to local helmet weights (.pt) or leave blank to auto-download")
    parser.add_argument("--helmet-conf", type=float, default=0.35,
                        help="Helmet detection confidence (default: 0.35)")
    args = parser.parse_args()

    input_path = Path(args.input)

    # Collect video files
    if input_path.is_dir():
        videos = sorted([f for f in input_path.iterdir()
                         if f.suffix.lower() in VIDEO_EXTENSIONS])
        if not videos:
            print(f"No video files found in: {input_path}")
            exit(1)
        print(f"Found {len(videos)} video(s) in {input_path}")
    else:
        videos = [input_path]

    # Output directory
    out_dir = Path(args.output_dir) if args.output_dir else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)

    for video in videos:
        if out_dir:
            output_file = str(out_dir / (video.stem + "_output.mp4"))
        else:
            output_file = str(video.parent / (video.stem + "_output.mp4"))

        process_video(
            str(video), output_file,
            args.model, args.conf,
            args.helmet_model, args.helmet_conf,
        )
