"""本地 YOLO 人体 / 头部检测，纯 CPU，不上传任何画面。

人体框 = YOLOv8 的 person 类检测框；
头部框 = 人体框顶部区域（比例可调），对戴头盔/游戏角色也稳定，不依赖人脸特征。

推理走 ultralytics（内部用 onnxruntime 跑本地 ONNX），避免手写解码出错。
独立检测线程跑推理，抓屏线程只画缓存框，互不阻塞。

跟踪模式：IoU 匹配目标 ID + EMA 平滑框位 + 短丢失保持，
让框稳定贴着目标走，不随逐帧检测抖动。仅用于画面标注/统计。
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

MODEL_PATH = Path(__file__).parent / "models" / "yolov8n.onnx"


def _iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


class Detector:
    """异步检测：submit() 提交帧副本，annotate() 只画最新缓存框。"""

    def __init__(self) -> None:
        self.face_on = True          # 头部框
        self.body_on = True          # 人体框
        self.confidence = 0.30       # 检测置信度阈值
        self.interval = 0.15         # 检测间隔（秒）
        self.detect_width = 960      # 检测用的降采样宽度
        self.head_ratio = 0.30       # 头部框占人体框高度的比例
        self.tracking = True         # 目标跟踪（ID + 平滑）
        self.smoothing = 0.45        # EMA 系数：越大跟得越快，越小越稳
        self.max_missed = 4          # 连续丢失多少帧后移除跟踪
        self.max_targets = 1         # 同时显示的目标数上限（0 = 全部）
        self.running = True

        if not MODEL_PATH.exists():
            raise RuntimeError(f"模型文件缺失: {MODEL_PATH}")
        self._model = YOLO(str(MODEL_PATH), task="detect")

        self._lock = threading.Lock()
        self._boxes_head: list[tuple[int, int, int, int]] = []
        self._boxes_body: list[tuple[int, int, int, int]] = []
        self._ids: list[int] = []
        self._shape = (0, 0)
        self._counts = {"face": 0, "body": 0, "tracks": 0}
        self._boxes_stamp = 0.0
        self._pending: np.ndarray | None = None
        self._last_submit = 0.0
        self._wake = threading.Event()

        self._tracks: list[dict] = []
        self._next_id = 1

        threading.Thread(target=self._worker, daemon=True, name="yolo-detect").start()

    def configure(self, payload: dict) -> dict:
        reset = False
        if "face" in payload:
            self.face_on = bool(payload["face"])
        if "body" in payload:
            self.body_on = bool(payload["body"])
        if "confidence" in payload:
            self.confidence = float(np.clip(payload["confidence"], 0.05, 0.95))
            reset = True
        if "tracking" in payload:
            new = bool(payload["tracking"])
            reset = reset or new != self.tracking
            self.tracking = new
        if "smoothing" in payload:
            self.smoothing = float(np.clip(payload["smoothing"], 0.05, 1.0))
        if "max_missed" in payload:
            self.max_missed = int(np.clip(int(payload["max_missed"]), 0, 20))
        if "max_targets" in payload:
            self.max_targets = int(np.clip(int(payload["max_targets"]), 0, 32))
        if any(k in payload for k in ("face", "body", "confidence")):
            self._last_submit = 0.0
        if reset:
            self._reset_tracks()
        return {"face": self.face_on, "body": self.body_on,
                "confidence": self.confidence, "tracking": self.tracking,
                "smoothing": self.smoothing, "max_missed": self.max_missed,
                "max_targets": self.max_targets}

    def _reset_tracks(self) -> None:
        with self._lock:
            self._tracks = []
            self._next_id = 1

    def status(self) -> dict:
        with self._lock:
            return dict(self._counts)

    def current_boxes(self) -> tuple[list[tuple[int, int, int, int]], list[tuple[int, int, int, int]]]:
        """返回当前缓存的 (人体框, 头部框)，供分析工具消费。"""
        with self._lock:
            return list(self._boxes_body), list(self._boxes_head)

    def current_targets(self) -> list[dict]:
        """返回带 ID 的跟踪目标，用于画面标注与分析统计。"""
        with self._lock:
            return [{"id": tid,
                     "body": list(b), "head": list(h)}
                    for tid, b, h in zip(self._ids, self._boxes_body, self._boxes_head)]

    def boxes_stamp(self) -> float:
        """返回缓存框最近一次更新时间，避免逐帧重复移动鼠标。"""
        with self._lock:
            return self._boxes_stamp

    def submit(self, frame_bgr: np.ndarray) -> None:
        """抓屏线程调用：限频提交帧副本，不等待推理。"""
        now = time.perf_counter()
        if now - self._last_submit < self.interval:
            return
        self._last_submit = now
        h, w = frame_bgr.shape[:2]
        with self._lock:
            if self._shape and self._shape != (w, h):
                # 切换显示器/分辨率后旧坐标失效，重开跟踪
                self._tracks = []
                self._next_id = 1
            self._shape = (w, h)
        scale = min(1.0, self.detect_width / w)
        small = cv2.resize(frame_bgr, None, fx=scale, fy=scale,
                           interpolation=cv2.INTER_AREA) if scale < 1.0 else frame_bgr.copy()
        self._pending = small
        self._wake.set()

    def annotate(self, frame_bgr: np.ndarray) -> np.ndarray:
        """抓屏线程调用：只画缓存框，不做推理。"""
        out = frame_bgr.copy()
        with self._lock:
            heads = list(self._boxes_head)
            bodies = list(self._boxes_body)
            ids = list(self._ids)
            tracking = self.tracking
        if self.body_on:
            for i, (x1, y1, x2, y2) in enumerate(bodies):
                label = f"BODY#{ids[i]}" if tracking and i < len(ids) else "BODY"
                cv2.rectangle(out, (x1, y1), (x2, y2), (60, 220, 110), 2)
                cv2.putText(out, label, (x1, max(18, y1 - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (60, 220, 110), 1, cv2.LINE_AA)
        if self.face_on:
            for i, (x1, y1, x2, y2) in enumerate(heads):
                label = f"HEAD#{ids[i]}" if tracking and i < len(ids) else "HEAD"
                cv2.rectangle(out, (x1, y1), (x2, y2), (80, 220, 255), 2)
                cv2.putText(out, label, (x1, max(18, y1 - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (80, 220, 255), 1, cv2.LINE_AA)
        return out

    # ---------- 跟踪 ----------
    def _apply_tracking(self, dets: list[tuple[tuple[int, int, int, int], float]]) -> tuple[list[tuple[int, int, int, int]], list[int]]:
        """IoU 贪心匹配 + EMA 平滑 + 短丢失外推。"""
        tracks = self._tracks
        if not tracks:
            for box, score in dets:
                tracks.append({"id": self._next_id, "box": tuple(float(v) for v in box),
                               "vel": (0.0, 0.0, 0.0, 0.0), "missed": 0,
                               "score": float(score)})
                self._next_id += 1
            return self._limit(tracks)

        # 用上次速度做轻微外推，避免跟丢时框停在原地
        for t in tracks:
            t["box"] = tuple(t["box"][i] + t["vel"][i] * 0.6 for i in range(4))
            t["matched"] = False

        alpha = self.smoothing
        for det, score in dets:
            db = tuple(float(v) for v in det)
            best, best_iou = None, 0.25
            for t in tracks:
                if t["matched"]:
                    continue
                iou = _iou(db, t["box"])
                if iou > best_iou:
                    best, best_iou = t, iou
            if best is None:
                tracks.append({"id": self._next_id, "box": db,
                               "vel": (0.0, 0.0, 0.0, 0.0), "missed": 0,
                               "score": float(score), "matched": True})
                self._next_id += 1
            else:
                nb = tuple(alpha * db[i] + (1 - alpha) * best["box"][i] for i in range(4))
                best["vel"] = tuple((nb[i] - best["box"][i]) * 0.7 for i in range(4))
                best["box"] = nb
                best["score"] = float(score)
                best["missed"] = 0
                best["matched"] = True

        alive: list[dict] = []
        for t in tracks:
            if t["matched"]:
                alive.append(t)
            else:
                t["missed"] += 1
                if t["missed"] <= self.max_missed:
                    alive.append(t)
        self._tracks = alive
        return self._limit(alive)

    def _limit(self, tracks: list[dict]) -> tuple[list[tuple[int, int, int, int]], list[int]]:
        """按置信度取前 max_targets 个用于显示（0 表示不限制）。"""
        chosen = tracks
        if self.max_targets > 0:
            chosen = sorted(tracks, key=lambda t: t.get("score", 0.0), reverse=True)[:self.max_targets]
        return ([tuple(int(round(t["box"][i])) for i in range(4)) for t in chosen],
                [t["id"] for t in chosen])


    @staticmethod
    def _make_head(box: tuple[int, int, int, int], head_ratio: float,
                   src_w: int, src_h: int) -> tuple[int, int, int, int]:
        x1, y1, x2, y2 = box
        bw, bh = x2 - x1, y2 - y1
        hw, hh = int(bw * 0.45), int(bh * head_ratio)
        cx = (x1 + x2) // 2
        return (max(0, cx - hw // 2), max(0, y1 - hh // 5),
                min(src_w, cx + hw // 2), max(0, y1 + hh - hh // 5))

    # ---------- 检测线程 ----------
    def _worker(self) -> None:
        while self.running:
            self._wake.wait(timeout=0.5)
            self._wake.clear()
            frame = self._pending
            if frame is None:
                continue
            self._pending = None

            w, h = frame.shape[1], frame.shape[0]
            with self._lock:
                src_w, src_h = self._shape
            inv_x = src_w / w
            inv_y = src_h / h

            raw: list[tuple[tuple[int, int, int, int], float]] = []
            try:
                results = self._model(frame, conf=self.confidence, classes=[0],
                                      verbose=False, device="cpu")
                boxes = results[0].boxes
                if boxes is not None:
                    for b, s in zip(boxes.xyxy.cpu().numpy(), boxes.conf.cpu().numpy()):
                        x1, y1, x2, y2 = b
                        raw.append(((int(round(float(x1) * inv_x)), int(round(float(y1) * inv_y)),
                                     int(round(float(x2) * inv_x)), int(round(float(y2) * inv_y))),
                                    float(s)))
            except Exception as exc:
                print(f"[detect:yolo] {type(exc).__name__}: {exc}")

            if self.tracking:
                bodies, ids = self._apply_tracking(raw)
            else:
                self._tracks = []
                ranked = sorted(raw, key=lambda x: -x[1])
                if self.max_targets > 0:
                    ranked = ranked[:self.max_targets]
                bodies, ids = [b for b, _ in ranked], []
            heads = [self._make_head(b, self.head_ratio, src_w, src_h) for b in bodies]

            with self._lock:
                self._boxes_body = bodies
                self._boxes_head = heads
                self._ids = ids
                self._counts = {"face": len(heads), "body": len(bodies),
                                "tracks": len(self._tracks) if self.tracking else 0}
                self._boxes_stamp = time.perf_counter()
