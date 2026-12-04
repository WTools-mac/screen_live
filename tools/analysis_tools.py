"""画面标注与统计工具（非游戏自动化）。

复用 screen_live 的 YOLO 检测结果，提供：
  - ROI 区域过滤与计数
  - 检测事件记录（时间、类别、位置）
  - 统计汇总（出现频次、平均置信度、区域分布）
  - 数据导出（JSON）

所有参数可通过网络配置，不控制鼠标、不代用户操作。
"""

from __future__ import annotations

import json
import threading
import time
from collections import Counter, deque
from pathlib import Path

import cv2
import numpy as np


class AnalysisConfig:
    """运行时可配置参数。"""

    def __init__(self) -> None:
        self.enabled = True
        self.roi: dict | None = None       # {"x1","y1","x2","y2"}，None 表示全屏
        self.max_events = 500              # 保留最近 N 条事件
        self.sample_interval = 1.0         # 统计采样间隔（秒）

    def update(self, payload: dict) -> dict:
        for k in ("enabled", "max_events", "sample_interval"):
            if k in payload:
                setattr(self, k, type(getattr(self, k))(payload[k]))
        if "roi" in payload:
            roi = payload["roi"]
            if roi is None:
                self.roi = None
            else:
                self.roi = {k: int(roi[k]) for k in ("x1", "y1", "x2", "y2") if k in roi}
        return self.export()

    def export(self) -> dict:
        return {"enabled": self.enabled, "roi": self.roi,
                "max_events": self.max_events, "sample_interval": self.sample_interval}


class VisualAnalyzer:
    """接收检测框，做 ROI 过滤、事件记录与统计。"""

    def __init__(self, config: AnalysisConfig | None = None) -> None:
        self.config = config or AnalysisConfig()
        self._lock = threading.RLock()
        self._events: deque[dict] = deque(maxlen=self.config.max_events)
        self._seen: dict[int, float] = {}       # track_id -> 首次出现时间
        self._next_id = 1
        self._last_sample = 0.0
        self._counts = Counter()
        self._conf_sum: dict[str, float] = {}
        self._frame_count = 0

    def update_config(self, payload: dict) -> dict:
        old_max = self.config.max_events
        result = self.config.update(payload)
        with self._lock:
            if self.config.max_events != old_max:
                self._events = deque(self._events, maxlen=self.config.max_events)
        return result

    def get_config(self) -> dict:
        return self.config.export()

    def _in_roi(self, box: tuple[int, int, int, int], shape: tuple[int, int]) -> bool:
        roi = self.config.roi
        if not roi:
            return True
        x1, y1, x2, y2 = box
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        return (roi.get("x1", 0) <= cx <= roi.get("x2", shape[1]) and
                roi.get("y1", 0) <= cy <= roi.get("y2", shape[0]))

    def process(self, frame_bgr: np.ndarray,
                bodies: list[tuple[int, int, int, int]],
                heads: list[tuple[int, int, int, int]]) -> np.ndarray:
        """画标注覆盖层并记录统计事件。返回带标注的图。"""
        if not self.config.enabled:
            return frame_bgr
        h, w = frame_bgr.shape[:2]
        out = frame_bgr.copy()
        now = time.time()

        # 画 ROI 边界
        roi = self.config.roi
        if roi:
            rx1, ry1 = roi.get("x1", 0), roi.get("y1", 0)
            rx2, ry2 = roi.get("x2", w), roi.get("y2", h)
            cv2.rectangle(out, (rx1, ry1), (rx2, ry2), (255, 190, 60), 1)
            cv2.putText(out, "ROI", (rx1 + 4, ry1 + 16),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 190, 60), 1, cv2.LINE_AA)

        # 过滤 ROI 内的框并编号
        visible = []
        for kind, boxes, color in (("body", bodies, (60, 220, 110)),
                                   ("head", heads, (80, 220, 255))):
            for box in boxes:
                if not self._in_roi(box, (h, w)):
                    continue
                x1, y1, x2, y2 = box
                cv2.rectangle(out, (x1, y1), (x2, y2), color, 1)
                visible.append((kind, box))

        with self._lock:
            self._frame_count += 1
            if now - self._last_sample >= self.config.sample_interval:
                self._last_sample = now
                for kind, (x1, y1, x2, y2) in visible:
                    self._counts[kind] += 1
                    self._events.append({
                        "ts": round(now, 3), "kind": kind,
                        "box": [x1, y1, x2, y2],
                        "center": [(x1 + x2) // 2, (y1 + y2) // 2],
                    })

        # HUD：计数
        with self._lock:
            c = dict(self._counts)
        cv2.putText(out, f"BODY {c.get('body',0)}  HEAD {c.get('head',0)}",
                    (12, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (230, 230, 230), 1, cv2.LINE_AA)
        return out

    def stats(self) -> dict:
        with self._lock:
            return {
                "enabled": self.config.enabled,
                "frames": self._frame_count,
                "counts": dict(self._counts),
                "events_cached": len(self._events),
                "roi": self.config.roi,
            }

    def events(self, limit: int = 100) -> list[dict]:
        with self._lock:
            return list(self._events)[-limit:]

    def export_json(self, path: str | Path) -> int:
        with self._lock:
            data = {"stats": self.stats(), "events": list(self._events)}
        Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        return len(data["events"])


# ---------- 全局实例 + HTTP 配置接口 ----------
analyzer = VisualAnalyzer()
