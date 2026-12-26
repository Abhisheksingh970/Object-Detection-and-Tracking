"""Real-time object detection (YOLOv8) and tracking (SORT / Deep SORT)."""
import argparse
import csv
import time
from collections import defaultdict, deque

import cv2
import torch
from ultralytics import YOLO

from sort import Sort


def parse_args():
    p = argparse.ArgumentParser(description="Object detection and tracking")
    p.add_argument("--source", default="0", help="webcam index (0) or video file path")
    p.add_argument("--model", default="yolov8n.pt", help="yolov8n/s/m/l/x.pt")
    p.add_argument("--tracker", choices=["sort", "deepsort"], default="sort")
    p.add_argument("--conf", type=float, default=0.4, help="detection confidence")
    p.add_argument("--classes", type=int, nargs="*", help="COCO ids, e.g. 0=person 2=car")
    p.add_argument("--output", help="save annotated video, e.g. output.mp4")
    p.add_argument("--log", help="save tracking results, e.g. tracks.csv")
    p.add_argument("--no-show", action="store_true", help="run without a window")
    return p.parse_args()


def detect(model, frame, conf, classes, device):
    """Return list of (x1,y1,x2,y2,conf,cls)."""
    result = model(frame, conf=conf, classes=classes, device=device, verbose=False)[0]
    return [(*b[:4], b[4], int(b[5])) for b in result.boxes.data.cpu().numpy()]


def build_tracker(name):
    """Return a function: (detections, frame) -> list of (box, id, cls, conf)."""
    if name == "sort":
        sort = Sort(max_age=30, min_hits=3, iou_threshold=0.3)
        return lambda dets, frame: sort.update(dets)

    from deep_sort_realtime.deepsort_tracker import DeepSort
    gpu = torch.cuda.is_available()
    
    
        
    original_load = torch.load
    torch.load = lambda *a, **k: original_load(*a, **{**k, "weights_only": False})
    try:
        deep = DeepSort(max_age=30, n_init=3, embedder="mobilenet", half=gpu,
                        embedder_gpu=gpu, bgr=True)
    finally:
        torch.load = original_load
    
    

    def update(dets, frame):
        ds = [([x1, y1, x2 - x1, y2 - y1], c, k) for x1, y1, x2, y2, c, k in dets
              if x2 - x1 > 1 and y2 - y1 > 1]
        return [(t.to_ltrb(), t.track_id, t.get_det_class(), t.get_det_conf())
                for t in deep.update_tracks(ds, frame=frame)
                if t.is_confirmed() and t.time_since_update == 0]

    return update


def color_for(track_id):
    n = int(track_id)
    return ((37 * n) % 255, (17 * n + 90) % 255, (29 * n + 160) % 255)


def draw(frame, tracks, names, trails):
    for box, tid, cls, conf in tracks:
        x1, y1, x2, y2 = map(int, box)
        color = color_for(tid)
        label = f"ID {tid} {names[cls]}" + (f" {conf:.2f}" if conf is not None else "")
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        top = max(y1, h + 8)
        cv2.rectangle(frame, (x1, top - h - 8), (x1 + w + 4, top), color, -1)
        cv2.putText(frame, label, (x1 + 2, top - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 255), 2)
        trails[tid].append(((x1 + x2) // 2, (y1 + y2) // 2))
        pts = list(trails[tid])
        for a, b in zip(pts, pts[1:]):
            cv2.line(frame, a, b, color, 2)


def main():
    args = parse_args()
    device = 0 if torch.cuda.is_available() else "cpu"
    model = YOLO(args.model)          # weights download automatically on first run
    tracker = build_tracker(args.tracker)

    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"Could not open video source: {args.source}")

    writer = log_file = log = None
    if args.log:
        log_file = open(args.log, "w", newline="")
        log = csv.writer(log_file)
        log.writerow(["frame", "id", "class", "x1", "y1", "x2", "y2"])

    trails = defaultdict(lambda: deque(maxlen=30))
    seen = defaultdict(set)           # class name -> unique track ids
    frame_no, fps = 0, 0.0

    try:
        while True:
            start = time.time()
            ok, frame = cap.read()
            if not ok:
                break
            frame_no += 1

            dets = detect(model, frame, args.conf, args.classes, device)
            tracks = tracker(dets, frame)

            for box, tid, cls, _ in tracks:
                seen[model.names[cls]].add(tid)
                if log:
                    log.writerow([frame_no, tid, model.names[cls], *map(int, box)])

            draw(frame, tracks, model.names, trails)
            now_fps = 1 / max(time.time() - start, 1e-6)
            fps = now_fps if frame_no == 1 else 0.9 * fps + 0.1 * now_fps
            cv2.putText(frame, f"FPS: {fps:.1f}  Objects: {len(tracks)}  [{args.tracker}]",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

            if args.output:
                if writer is None:
                    h, w = frame.shape[:2]
                    writer = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"),
                                             cap.get(cv2.CAP_PROP_FPS) or 20, (w, h))
                writer.write(frame)

            if not args.no_show:
                cv2.imshow("Object Detection and Tracking", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        cap.release()
        if writer:
            writer.release()
        if log_file:
            log_file.close()
        cv2.destroyAllWindows()

    print(f"Processed {frame_no} frames. Unique IDs per class:")
    for name, ids in seen.items():
        print(f"  {name}: {len(ids)}")


if __name__ == "__main__":
    main()
