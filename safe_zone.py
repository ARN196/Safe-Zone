# models/safe_zone.py
import cv2
import numpy as np
from ultralytics import YOLO
from shapely.geometry import Polygon
from tqdm import tqdm
import os
import argparse

BASE_DIR = os.path.dirname(os.path.dirname(__file__))
INPUT_DIR = os.path.join(BASE_DIR, "data", "input_videos")
OUTPUT_DIR = os.path.join(BASE_DIR, "data", "output_videos")
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ✅ Add this function
def load_yolo_model():
    """
    Loads YOLOv8n model for person detection.
    """
    try:
        model = YOLO("yolov8n.pt")
        print("✅ YOLOv8n model loaded successfully for Safe Zone Detection.")
        return model
    except Exception as e:
        print(f"❌ Failed to load YOLOv8n model: {e}")
        return None


def run_safe_zone(input_video, safe_zone_points, output_name="output_safezone.mp4", progress_callback=None):
    input_path = os.path.join(INPUT_DIR, input_video)
    output_path = os.path.join(OUTPUT_DIR, output_name)

    cap = cv2.VideoCapture(input_path)
    ret, first_frame = cap.read()
    if not ret:
        print("❌ Could not read video.")
        return None

    h, w = first_frame.shape[:2]
    polygon = Polygon(safe_zone_points)

    model = load_yolo_model()
    if model is None:
        return None

    frame_skip = 3
    resize_width = 640
    scale_factor = resize_width / w if w > resize_width else 1.0

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    fps = int(cap.get(cv2.CAP_PROP_FPS)) or 25
    out = cv2.VideoWriter(output_path, fourcc, fps // frame_skip, (w, h))

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print("\n⚙️ Processing Safe Zone video...\n")

    for i in tqdm(range(0, total_frames, frame_skip), desc="Processing", unit="frame"):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ret, frame = cap.read()
        if not ret:
            break

        small = cv2.resize(frame, (int(w * scale_factor), int(h * scale_factor)))
        results = model(small, verbose=False)

        for r in results:
            for box in r.boxes:
                cls = int(box.cls[0])
                if model.names[cls] != "person":
                    continue

                x1, y1, x2, y2 = [int(v / scale_factor) for v in box.xyxy[0]]
                person_box = Polygon([(x1, y1), (x2, y1), (x2, y2), (x1, y2)])

                if polygon.intersects(person_box):
                    color, label = (0, 255, 0), "Safe"
                else:
                    color, label = (0, 0, 255), "Unsafe"

                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, label, (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        cv2.polylines(frame, [np.array(safe_zone_points, np.int32)], True, (255, 255, 0), 2)
        out.write(frame)

        if progress_callback:
            progress_callback((i + 1) / total_frames, f"Processing frame {i + 1}/{total_frames}")

    cap.release()
    out.release()
    print(f"\n✅ Saved as {output_path}")
    return output_path


def _parse_polygon(arg: str):
    if not arg:
        return None
    pts = []
    try:
        for pair in arg.split(";"):
            x, y = pair.split(",")
            pts.append((int(float(x)), int(float(y))))
        if len(pts) >= 3:
            return pts
    except Exception:
        pass
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--safe-zone", type=str, default="")
    ap.add_argument("--poly-scale", type=float, default=1.0)
    ap.add_argument("--person-conf", type=float, default=0.50)
    ap.add_argument("--fullscreen", action="store_true")
    args = ap.parse_args()

    pts = _parse_polygon(args.safe_zone)
    if pts and 0 < args.poly_scale != 1.0:
        cx = sum(p[0] for p in pts) / len(pts)
        cy = sum(p[1] for p in pts) / len(pts)
        scaled = []
        for (x, y) in pts:
            sx = cx + (x - cx) * args.poly_scale
            sy = cy + (y - cy) * args.poly_scale
            scaled.append((int(round(sx)), int(round(sy))))
        pts = scaled
    polygon = Polygon(pts) if pts else None

    model = load_yolo_model()
    if model is None:
        raise RuntimeError("YOLO model failed to load")

    backend = getattr(cv2, 'CAP_DSHOW', None)
    if backend is None:
        backend = getattr(cv2, 'CAP_MSMF', getattr(cv2, 'CAP_ANY', 0))
    cap = cv2.VideoCapture(args.camera, backend)
    if not cap.isOpened():
        cap = cv2.VideoCapture(args.camera, getattr(cv2, 'CAP_ANY', 0))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera index {args.camera}")

    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        fourcc = cv2.VideoWriter_fourcc(*'MJPG')
        cap.set(cv2.CAP_PROP_FOURCC, fourcc)
        if args.width > 0: cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        if args.height > 0: cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
        cap.set(cv2.CAP_PROP_FPS, 30)
    except Exception:
        pass

    win_name = "Webcam - Safe Zone"
    try:
        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
        if args.fullscreen:
            cv2.setWindowProperty(win_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    except Exception:
        pass

    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        results = model(frame, verbose=False, conf=args.person_conf)
        for r in results:
            for box in getattr(r, 'boxes', []):
                cls = int(box.cls[0])
                if model.names.get(cls, str(cls)) != "person":
                    continue
                x1, y1, x2, y2 = [int(v) for v in box.xyxy[0]]
                color = (0, 255, 255)
                label = "Unknown"
                if polygon is not None:
                    person_poly = Polygon([(x1, y1), (x2, y1), (x2, y2), (x1, y2)])
                    inside = polygon.intersects(person_poly)
                    color = (0, 255, 0) if inside else (0, 0, 255)
                    label = "Safe" if inside else "Unsafe"
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                if label != "Unknown":
                    cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        if polygon is not None and pts is not None:
            cv2.polylines(frame, [np.array(pts, np.int32)], True, (255, 255, 0), 2)
        cv2.imshow(win_name, frame)
        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord('q'), ord('Q')):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
