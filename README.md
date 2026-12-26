# Object Detection and Tracking

## Setup (Python 3.9 to 3.12)
    python -m venv venv
    venv\Scripts\activate          # Linux/Mac: source venv/bin/activate
    pip install -r requirements.txt

## Run
    python main.py                                   # webcam + SORT
    python main.py --source video.mp4                # video file
    python main.py --tracker deepsort                # webcam + Deep SORT
    python main.py --classes 0 2                     # only person and car
    python main.py --source video.mp4 --output out.mp4 --log tracks.csv
Press q to quit. The first run needs internet to download the YOLO weights.

## Working
Frame (OpenCV) -> YOLOv8 detection -> tracker assigns IDs -> draw boxes, labels, trails -> display

- YOLOv8: single-stage detector pre-trained on COCO (80 classes).
- SORT: a Kalman filter predicts each box; the Hungarian algorithm matches
  predictions to detections using IoU. Fast, but IDs can change after occlusion.
- Deep SORT: also compares appearance features from a CNN, so IDs survive
  occlusion better, at lower speed.
