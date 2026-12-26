"""SORT: Simple Online and Realtime Tracking (Kalman filter + Hungarian matching)."""
import numpy as np
from scipy.optimize import linear_sum_assignment


def iou_matrix(a, b):
    """IoU between every box in a (N,4) and b (M,4), boxes as x1,y1,x2,y2."""
    a, b = a[:, None, :], b[None, :, :]
    wh = np.clip(np.minimum(a[..., 2:], b[..., 2:]) - np.maximum(a[..., :2], b[..., :2]), 0, None)
    inter = wh[..., 0] * wh[..., 1]
    area_a = (a[..., 2] - a[..., 0]) * (a[..., 3] - a[..., 1])
    area_b = (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])
    return inter / (area_a + area_b - inter + 1e-9)


def to_z(box):
    """x1,y1,x2,y2 -> centre x, centre y, area, aspect ratio."""
    w, h = box[2] - box[0], box[3] - box[1]
    return np.array([box[0] + w / 2, box[1] + h / 2, w * h, w / (h + 1e-9)])


def to_box(x):
    w = np.sqrt(max(x[2] * x[3], 0))
    h = max(x[2], 0) / (w + 1e-9)
    return np.array([x[0] - w / 2, x[1] - h / 2, x[0] + w / 2, x[1] + h / 2])


class KalmanTrack:
    """One object. State: [cx, cy, area, ratio, vx, vy, v_area], constant velocity."""
    F = np.eye(7)
    F[0, 4] = F[1, 5] = F[2, 6] = 1
    H = np.eye(4, 7)
    R = np.diag([1., 1., 10., 10.])                      # measurement noise
    Q = np.diag([1., 1., 1., 0.01, 0.01, 0.01, 0.0001])  # process noise

    def __init__(self, box, cls, conf, track_id):
        self.x = np.zeros(7)
        self.x[:4] = to_z(box)
        self.P = np.diag([10., 10., 10., 10., 1e4, 1e4, 1e4])
        self.id, self.cls, self.conf = track_id, cls, conf
        self.hits, self.misses = 1, 0

    def predict(self):
        if self.x[2] + self.x[6] <= 0:
            self.x[6] = 0
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        if self.misses > 0:
            self.hits = 0
        self.misses += 1
        return to_box(self.x)

    def update(self, box, conf):
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ (to_z(box) - self.H @ self.x)
        self.P = (np.eye(7) - K @ self.H) @ self.P
        self.conf = conf
        self.hits += 1
        self.misses = 0


class Sort:
    def __init__(self, max_age=30, min_hits=3, iou_threshold=0.3):
        self.max_age, self.min_hits, self.iou_threshold = max_age, min_hits, iou_threshold
        self.tracks = []
        self.next_id = 1
        self.frame = 0

    def update(self, dets):
        """dets: list of (x1,y1,x2,y2,conf,cls). Returns list of (box, id, cls, conf)."""
        self.frame += 1
        predicted = np.array([t.predict() for t in self.tracks]).reshape(-1, 4)
        boxes = np.array([d[:4] for d in dets], dtype=float).reshape(-1, 4)

        matched = set()
        if len(boxes) and len(predicted):
            iou = iou_matrix(boxes, predicted)
            # never match objects of different classes
            for i, d in enumerate(dets):
                for j, t in enumerate(self.tracks):
                    if d[5] != t.cls:
                        iou[i, j] = 0
            for i, j in zip(*linear_sum_assignment(-iou)):
                if iou[i, j] >= self.iou_threshold:
                    self.tracks[j].update(boxes[i], dets[i][4])
                    matched.add(i)

        for i, d in enumerate(dets):
            if i not in matched:
                self.tracks.append(KalmanTrack(boxes[i], d[5], d[4], self.next_id))
                self.next_id += 1

        self.tracks = [t for t in self.tracks if t.misses <= self.max_age]

        return [(to_box(t.x), t.id, t.cls, t.conf) for t in self.tracks
                if t.misses == 0 and (t.hits >= self.min_hits or self.frame <= self.min_hits)]
