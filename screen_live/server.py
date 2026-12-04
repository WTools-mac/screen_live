"""实时屏幕推流服务：抓屏 -> 内存 -> 浏览器，不写入任何视频文件。"""

from __future__ import annotations

import argparse
import atexit
import io
import json
import os
import sys
import threading
import time
from collections import deque
from pathlib import Path

try:
    import ctypes
    from ctypes import wintypes
except Exception:
    ctypes = None
    wintypes = None

import cv2
import mss
import numpy as np
from flask import Flask, Response, jsonify, render_template, request
from PIL import Image

from detector import Detector
from recorder import file_stamp, fmt_time, recorder

# 分析工具（画面标注与统计）
sys.path.insert(0, str(Path(__file__).parent.parent / "tools"))
try:
    from analysis_tools import analyzer
    ANALYSIS_AVAILABLE = True
except Exception as _e:
    print(f"[analysis] 不可用: {_e}")
    analyzer = None
    ANALYSIS_AVAILABLE = False

# 虚拟键鼠（HID 桥客户端）：IP 可配置，网页手动控制
try:
    from hid_client import HIDClient, HIDConfig
    hid = HIDClient(HIDConfig())
    HID_AVAILABLE = True
except Exception as _e:
    print(f"[hid] 不可用: {_e}")
    hid = None
    HID_AVAILABLE = False

class _LogTee:
    """把 stdout 同时写到控制台与当前录制会话日志。"""

    def __init__(self, stream) -> None:
        self._stream = stream
        self._file = None
        self._lock = threading.RLock()

    @property
    def active(self) -> bool:
        return self._file is not None

    def set_file(self, handle) -> None:
        with self._lock:
            self._file = handle

    def close_file(self) -> None:
        with self._lock:
            handle, self._file = self._file, None
            if handle is not None:
                handle.close()

    def write_file(self, text: str) -> None:
        with self._lock:
            if self._file is not None:
                self._file.write(text)
                self._file.flush()

    def write(self, text: str) -> int:
        with self._lock:
            self._stream.write(text)
            if self._file is not None:
                self._file.write(text)
                self._file.flush()
        return len(text)

    def flush(self) -> None:
        with self._lock:
            self._stream.flush()
            if self._file is not None:
                self._file.flush()

    def fileno(self) -> int:
        try:
            return self._stream.fileno()
        except Exception:
            return -1

    def isatty(self) -> bool:
        return False


log_tee = _LogTee(sys.stdout)
sys.stdout = log_tee
_session_log: dict = {"path": None, "started": 0.0}


def _start_session_log() -> None:
    """开始录制时开启日志文件，文件名先带开始时间。"""
    if log_tee.active:
        return
    started = time.time()
    log_dir = recorder.out_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    path = log_dir / f"session_{file_stamp(started)}.log"
    handle = path.open("w", encoding="utf-8")
    log_tee.set_file(handle)
    _session_log.update(path=path, started=started)
    print(f"[log] 开始记录 {fmt_time(started)} -> {path}", flush=True)


def _stop_session_log() -> Path | None:
    """停止录制时关闭日志，并重命名为 开始时间_结束时间.log。"""
    if not log_tee.active:
        return None
    ended = time.time()
    old_path = _session_log["path"]
    target = old_path.with_name(
        f"session_{file_stamp(_session_log['started'])}_{file_stamp(ended)}.log")
    log_tee.write_file(f"[log] 结束记录 {fmt_time(ended)} -> {target}\n")
    log_tee.close_file()
    try:
        if target != old_path:
            old_path.rename(target)
    except OSError as exc:
        print(f"[log] 日志重命名失败: {exc}", flush=True)
        target = old_path
    print(f"[log] 结束记录 {fmt_time(ended)} -> {target}", flush=True)
    _session_log.update(path=None, started=0.0)
    return target


app = Flask(__name__)


def _cursor_pos() -> tuple[int, int] | None:
    """读取当前光标屏幕坐标（仅 Windows）。"""
    if ctypes is None or wintypes is None or not hasattr(ctypes, "windll"):
        return None
    pt = wintypes.POINT()
    if not ctypes.windll.user32.GetCursorPos(ctypes.byref(pt)):
        return None
    return int(pt.x), int(pt.y)


class ScreenStream:
    """后台线程持续抓屏，只保留最新一帧；多个浏览器客户端共享同一帧。"""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._frame: bytes | None = None
        self._seq = 0
        self._timestamps: deque[float] = deque(maxlen=60)
        self._seen: set[int] = set()

        self.monitor = 1          # mss: 0 表示全部屏幕拼成的虚拟大屏，1..N 为物理屏
        # MJPEG 默认走局域网友好档位：1080p 下约 3 MB/s（scale 70 / q 70 / 20fps）
        self.fps = 20
        self.quality = 70
        self.scale = 70           # 百分比，降低后可显著减少带宽
        self.running = True
        self.mouse_follow = True  # 画框前把鼠标移到主目标框中心
        self.mouse_zone_radius = 200  # 鼠标控制区半径（屏幕像素）
        self.mouse_gain = 4.98    # HID 桥实测位移增益：请求 1px 实际约 4.98px
        self._last_mouse_stamp = 0.0
        self._last_mouse_move = 0.0
        self._mouse_tries = 0
        self._mouse_log_at: dict[str, float] = {}
        self._mouse_tracking = False
        self._mouse_sent_at = 0.0
        self._mouse_origin = (0, 0)
        self._mouse_target = (0, 0)
        self._mouse_response_at = 0.0
        self._mouse_arrived_at = 0.0
        self.detector = Detector()

        threading.Thread(target=self._capture_loop, daemon=True, name="screen-capture").start()

    def _log_mouse(self, key: str, msg: str, interval: float = 1.0) -> None:
        now = time.perf_counter()
        if now - self._mouse_log_at.get(key, 0.0) < interval:
            return
        self._mouse_log_at[key] = now
        print(f"[mouse-follow] {msg}", flush=True)

    @staticmethod
    def _log_ts() -> str:
        t = time.time()
        return time.strftime("%H:%M:%S", time.localtime(t)) + f".{int((t % 1) * 1000):03d}"

    def _track_mouse_progress(self, pos: tuple[int, int] | None) -> None:
        """记录一次鼠标移动的响应时间与到位时间（毫秒）。"""
        if not self._mouse_tracking or pos is None:
            return
        now = time.perf_counter()
        ox, oy = self._mouse_origin
        tx, ty = self._mouse_target
        if not self._mouse_response_at and abs(pos[0] - ox) + abs(pos[1] - oy) >= 2:
            self._mouse_response_at = now
            print(f"[mouse-follow] RESPONSE {self._log_ts()} "
                  f"+{(now - self._mouse_sent_at) * 1000:.0f}ms cursor={pos}", flush=True)
        if not self._mouse_arrived_at and abs(pos[0] - tx) + abs(pos[1] - ty) <= 4:
            self._mouse_arrived_at = now
            print(f"[mouse-follow] ARRIVED {self._log_ts()} "
                  f"+{(now - self._mouse_sent_at) * 1000:.0f}ms cursor={pos}", flush=True)
            self._mouse_tracking = False

    @staticmethod
    def _zone_center(region: dict) -> tuple[float, float]:
        return (region.get("left", 0) + region.get("width", 0) / 2.0,
                region.get("top", 0) + region.get("height", 0) / 2.0)

    def _inside_mouse_zone(self, pos: tuple[int, int], region: dict) -> bool:
        cx, cy = self._zone_center(region)
        dx, dy = pos[0] - cx, pos[1] - cy
        return dx * dx + dy * dy <= self.mouse_zone_radius ** 2

    def _draw_mouse_zone(self, frame_bgr: np.ndarray) -> None:
        h, w = frame_bgr.shape[:2]
        r = max(4, int(round(self.mouse_zone_radius * self.scale / 100.0)))
        cx, cy = w // 2, h // 2
        cv2.circle(frame_bgr, (cx, cy), r, (60, 190, 255), 1, cv2.LINE_AA)
        cv2.circle(frame_bgr, (cx, cy), 3, (60, 190, 255), -1, cv2.LINE_AA)
        cv2.putText(frame_bgr, f"MOUSE ZONE r={self.mouse_zone_radius}",
                    (cx + 8, cy - 8), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (60, 190, 255), 1, cv2.LINE_AA)

    @staticmethod
    def _box_intersects_circle(box: tuple[int, int, int, int],
                               center: tuple[float, float], radius: float) -> bool:
        x1, y1, x2, y2 = box
        cx, cy = center
        nx = max(x1, min(cx, x2))
        ny = max(y1, min(cy, y2))
        return (nx - cx) ** 2 + (ny - cy) ** 2 <= radius ** 2

    @staticmethod
    def _clamp_to_circle(x: float, y: float, center: tuple[float, float],
                         radius: float) -> tuple[int, int]:
        cx, cy = center
        dx, dy = x - cx, y - cy
        d2 = dx * dx + dy * dy
        if d2 <= radius * radius:
            return int(round(x)), int(round(y))
        d = d2 ** 0.5
        s = radius / d
        return int(round(cx + dx * s)), int(round(cy + dy * s))

    def _resolve_mouse_target(self, region: dict, pos: tuple[int, int] | None) -> tuple[int, int, tuple[int, int], float, bool] | None:
        """鼠标跟随的全部限制条件集中在这里；返回 (dx, dy, cursor, stamp, new_target)。"""
        now = time.perf_counter()
        if not self.mouse_follow:
            self._mouse_tries = 0
            self._log_mouse("off", "mouse_follow=off, skip")
            return None
        if not HID_AVAILABLE or hid is None:
            self._mouse_tries = 0
            self._log_mouse("hid", f"HID unavailable (HID_AVAILABLE={HID_AVAILABLE}, hid={hid})")
            return None
        stamp = self.detector.boxes_stamp()
        age = now - stamp if stamp else float("inf")
        if stamp == 0.0 or age > 0.8:
            self._mouse_tries = 0
            self._log_mouse("stale", f"no fresh boxes, stamp={stamp:.2f}, age={age:.2f}s")
            return None
        new_target = stamp != self._last_mouse_stamp
        if not new_target and self._mouse_tries >= 3:
            self._log_mouse("settled", f"already corrected {self._mouse_tries} times, wait new box", interval=2.0)
            return None
        if now - self._last_mouse_move < 0.20:
            self._log_mouse("cooldown", "move cooldown, skip")
            return None

        targets = self.detector.current_targets()
        box = None
        if targets:
            box = targets[0].get("head") or targets[0].get("body")
        if not box:
            self._mouse_tries = 0
            self._last_mouse_stamp = stamp
            self._log_mouse("nobox", f"no head/body box, targets={len(targets)}, stamp={stamp:.2f}")
            return None

        if pos is None:
            self._log_mouse("cursor", "GetCursorPos failed, skip")
            return None
        cx, cy = self._zone_center(region)
        radius = float(self.mouse_zone_radius)
        if not self._inside_mouse_zone(pos, region):
            self._mouse_tries = 0
            self._log_mouse(
                "zone",
                f"cursor={pos} outside zone center=({cx:.0f},{cy:.0f}) r={radius:.0f}, skip",
            )
            return None

        scale = self.scale / 100.0
        offx, offy = region.get("left", 0), region.get("top", 0)
        x1, y1, x2, y2 = box
        box_screen = (offx + x1 / scale, offy + y1 / scale,
                      offx + x2 / scale, offy + y2 / scale)
        if not self._box_intersects_circle(box_screen, (cx, cy), radius):
            self._mouse_tries = 0
            self._last_mouse_stamp = stamp
            self._log_mouse(
                "box-out",
                f"box_screen={tuple(round(v) for v in box_screen)} does not intersect "
                f"zone center=({cx:.0f},{cy:.0f}) r={radius:.0f}, skip",
            )
            return None

        raw_x = (box_screen[0] + box_screen[2]) / 2.0
        raw_y = (box_screen[1] + box_screen[3]) / 2.0
        inner_r = max(4.0, radius - 4.0)
        target_x, target_y = self._clamp_to_circle(raw_x, raw_y, (cx, cy), inner_r)
        dx, dy = target_x - pos[0], target_y - pos[1]
        if abs(dx) + abs(dy) < 4:
            self._mouse_tries = 0
            self._last_mouse_stamp = stamp
            self._log_mouse(
                "arrived",
                f"cursor={pos} target=({target_x},{target_y}) delta=({dx},{dy}), stamp={stamp:.2f}",
            )
            return None
        return dx, dy, pos, stamp, new_target

    def _move_mouse_to_box(self, region: dict) -> None:
        """按 _resolve_mouse_target 的结果发送相对位移，并记录毫秒级时序。"""
        pos = _cursor_pos()
        self._track_mouse_progress(pos)
        resolved = self._resolve_mouse_target(region, pos)
        if resolved is None:
            return
        dx, dy, pos, stamp, new_target = resolved
        try:
            req_dx = int(round(dx / self.mouse_gain))
            req_dy = int(round(dy / self.mouse_gain))
            if req_dx or req_dy:
                target = (pos[0] + dx, pos[1] + dy)
                sent = time.perf_counter()
                self._mouse_sent_at = sent
                self._mouse_origin = pos
                self._mouse_target = target
                self._mouse_response_at = 0.0
                self._mouse_arrived_at = 0.0
                self._mouse_tracking = True
                print(f"[mouse-follow] SEND {self._log_ts()} origin={pos} target={target} "
                      f"delta=({dx},{dy}) gain={self.mouse_gain} req=({req_dx},{req_dy})", flush=True)
                hid.move(req_dx, req_dy)
                self._last_mouse_move = sent
                if new_target:
                    self._last_mouse_stamp = stamp
                    self._mouse_tries = 1
                else:
                    self._mouse_tries += 1
            else:
                self._log_mouse("zero", f"gain reduced request to zero, delta=({dx},{dy})")
                self._last_mouse_stamp = stamp
                self._mouse_tries = 0
        except Exception as exc:
            print(f"[mouse-follow] hid.move failed: {type(exc).__name__}: {exc}", flush=True)

    # ---------- 抓屏线程 ----------
    def _capture_loop(self) -> None:
        with mss.mss() as sct:
            while self.running:
                started = time.perf_counter()
                try:
                    index = min(max(self.monitor, 0), len(sct.monitors) - 1)
                    region = sct.monitors[index]
                    raw = sct.grab(region)
                    img = Image.frombytes("RGB", raw.size, raw.bgra, "raw", "BGRX")

                    if self.scale != 100:
                        w = max(1, round(img.width * self.scale / 100))
                        h = max(1, round(img.height * self.scale / 100))
                        img = img.resize((w, h), Image.Resampling.BILINEAR)

                    bgr = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)
                    if self.detector.face_on or self.detector.body_on:
                        self.detector.submit(bgr)
                        self._move_mouse_to_box(region)
                        bgr = self.detector.annotate(bgr)
                        if ANALYSIS_AVAILABLE and analyzer.config.enabled:
                            bodies, heads = self.detector.current_boxes()
                            bgr = analyzer.process(bgr, bodies, heads)
                    if self.mouse_follow:
                        self._draw_mouse_zone(bgr)
                    recorder.write(bgr)
                    img = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

                    buf = io.BytesIO()
                    img.save(buf, format="JPEG", quality=self.quality, subsampling=0)
                    data = buf.getvalue()

                    with self._cond:
                        self._frame = data
                        self._seq += 1
                        self._timestamps.append(time.perf_counter())
                        self._cond.notify_all()
                except Exception as exc:  # 抓屏失败时不要让线程退出
                    print(f"[capture] {type(exc).__name__}: {exc}")

                elapsed = time.perf_counter() - started
                time.sleep(max(0.0, 1.0 / self.fps - elapsed))

    # ---------- 供 HTTP 层使用 ----------
    def wait_frame(self, last_seq: int, timeout: float = 5.0) -> tuple[int, bytes | None]:
        with self._cond:
            if self._seq == last_seq:
                self._cond.wait_for(lambda: self._seq != last_seq, timeout=timeout)
            return self._seq, self._frame

    def current_frame(self) -> bytes | None:
        with self._cond:
            return self._frame

    def stats(self) -> dict:
        now = time.perf_counter()
        with self._cond:
            recent = [t for t in self._timestamps if now - t < 1.0]
            fps = round(len(recent), 1)
            size = len(self._frame) if self._frame else 0
            seq = self._seq
        return {
            "fps": fps,
            "target_fps": self.fps,
            "frame_kb": round(size / 1024, 1),
            "seq": seq,
            "clients": len(self._seen),
            "detection": self.detector.status(),
            "record": recorder.status(),
        }

    def monitors(self) -> list[dict]:
        with mss.mss() as sct:
            result = []
            for i, m in enumerate(sct.monitors):
                result.append({
                    "index": i,
                    "label": "全部屏幕（拼接）" if i == 0 else f"显示器 {i}",
                    "width": m["width"],
                    "height": m["height"],
                })
            return result

    def configure(self, payload: dict) -> dict:
        for key, low, high in (("fps", 1, 60), ("quality", 20, 100), ("scale", 25, 100)):
            if key in payload:
                value = int(payload[key])
                setattr(self, key, max(low, min(high, value)))
        if "monitor" in payload:
            self.monitor = max(0, min(int(payload["monitor"]), 8))
        if "mouse_follow" in payload:
            self.mouse_follow = bool(payload["mouse_follow"])
            self._mouse_tries = 0
            cancelled = 0
            if not self.mouse_follow and HID_AVAILABLE and hid is not None:
                cancelled = hid.cancel_pending_moves()
            print(f"[mouse-follow] config mouse_follow={self.mouse_follow} "
                  f"pid={os.getpid()} cancelled_pending_moves={cancelled}", flush=True)
        if "mouse_gain" in payload:
            self.mouse_gain = float(np.clip(float(payload["mouse_gain"]), 1.0, 10.0))
        if "mouse_zone_radius" in payload:
            self.mouse_zone_radius = int(np.clip(int(payload["mouse_zone_radius"]), 40, 1000))
        detect_cfg = {k: payload[k] for k in
                      ("face", "body", "confidence", "tracking", "smoothing",
                       "max_missed", "max_targets")
                      if k in payload}
        if detect_cfg:
            self.detector.configure(detect_cfg)
        return {
            "monitor": self.monitor,
            "fps": self.fps,
            "quality": self.quality,
            "scale": self.scale,
            "mouse_follow": self.mouse_follow,
            "mouse_gain": self.mouse_gain,
            "mouse_zone_radius": self.mouse_zone_radius,
            "face": self.detector.face_on,
            "body": self.detector.body_on,
            "confidence": self.detector.confidence,
            "tracking": self.detector.tracking,
            "smoothing": self.detector.smoothing,
            "max_missed": self.detector.max_missed,
            "max_targets": self.detector.max_targets,
        }


stream = ScreenStream()


def _shutdown_record() -> None:
    """服务退出前收尾录制，避免 mp4 缺 moov 无法播放。"""
    try:
        if recorder.status().get("state") != "idle":
            recorder.stop()
            print("[record] 服务退出前已保存录制文件", flush=True)
    except Exception as exc:
        print(f"[record] 退出收尾失败: {type(exc).__name__}: {exc}", flush=True)
    finally:
        _stop_session_log()


atexit.register(_shutdown_record)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/video")
def video():
    """MJPEG 流：每帧独立，浏览器边收边显示，历史帧不保留。"""

    def generate():
        client_id = id(threading.current_thread())
        with stream._cond:
            stream._seen.add(client_id)
        last_seq = -1
        try:
            while True:
                seq, frame = stream.wait_frame(last_seq)
                last_seq = seq
                if frame is None:
                    continue
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n"
                    b"Content-Length: " + str(len(frame)).encode("ascii") + b"\r\n\r\n"
                    + frame + b"\r\n"
                )
        finally:
            with stream._cond:
                stream._seen.discard(client_id)

    return Response(
        generate(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-store, no-cache, must-revalidate", "Pragma": "no-cache"},
    )


@app.route("/api/frame")
def single_frame():
    """取单张当前帧（供其他程序直接消费实时数据）。"""
    frame = stream.current_frame()
    if frame is None:
        return Response(status=503)
    return Response(frame, mimetype="image/jpeg", headers={"Cache-Control": "no-store"})


@app.route("/api/monitors")
def monitors():
    return jsonify(stream.monitors())


@app.route("/api/config", methods=["GET", "POST"])
def config():
    if request.method == "POST":
        return jsonify(stream.configure(request.get_json(silent=True) or {}))
    return jsonify({"monitor": stream.monitor, "fps": stream.fps,
                    "quality": stream.quality, "scale": stream.scale,
                    "face": stream.detector.face_on, "body": stream.detector.body_on,
                    "confidence": stream.detector.confidence,
                    "tracking": stream.detector.tracking,
                    "smoothing": stream.detector.smoothing,
                    "max_missed": stream.detector.max_missed,
                    "max_targets": stream.detector.max_targets})


@app.route("/api/stats")
def stats():
    return jsonify(stream.stats())


@app.route("/api/detections")
def detections():
    """当前帧检测/跟踪坐标（只读数据）。

    返回每个目标的 id、人体框 [x1,y1,x2,y2]、头部框 [x1,y1,x2,y2]、
    中心点 cx/cy，单位为屏幕像素。供画面标注、统计与学习分析使用。
    """
    targets = stream.detector.current_targets()
    out = []
    for t in targets:
        b, h = t["body"], t["head"]
        out.append({
            "id": t["id"],
            "body": b,
            "head": h,
            "body_center": [(b[0] + b[2]) // 2, (b[1] + b[3]) // 2],
            "head_center": [(h[0] + h[2]) // 2, (h[1] + h[3]) // 2],
        })
    return jsonify({"width": stream.detector._shape[0],
                    "height": stream.detector._shape[1],
                    "targets": out})


# ---------- 画面分析：配置 / 统计 / 事件 / 导出 ----------
@app.route("/api/analysis/config", methods=["GET", "POST"])
def analysis_config():
    if not ANALYSIS_AVAILABLE:
        return jsonify({"error": "分析模块不可用"}), 503
    if request.method == "POST":
        return jsonify(analyzer.update_config(request.get_json(silent=True) or {}))
    return jsonify(analyzer.get_config())


@app.route("/api/analysis/stats")
def analysis_stats():
    if not ANALYSIS_AVAILABLE:
        return jsonify({"error": "分析模块不可用"}), 503
    return jsonify(analyzer.stats())


@app.route("/api/analysis/events")
def analysis_events():
    if not ANALYSIS_AVAILABLE:
        return jsonify({"error": "分析模块不可用"}), 503
    limit = int(request.args.get("limit", 100))
    return jsonify(analyzer.events(limit))


@app.route("/api/analysis/export")
def analysis_export():
    if not ANALYSIS_AVAILABLE:
        return jsonify({"error": "分析模块不可用"}), 503
    out = Path(__file__).parent / "analysis_export.json"
    n = analyzer.export_json(out)
    return jsonify({"file": str(out), "events": n})


# ---------- 虚拟键鼠：IP 配置 / 状态 / 手动控制 ----------
@app.route("/api/hid/config", methods=["GET", "POST"])
def hid_config():
    if not HID_AVAILABLE:
        return jsonify({"error": "HID 模块不可用"}), 503
    if request.method == "POST":
        p = request.get_json(silent=True) or {}
        keys = ("base_url", "timeout", "max_dx", "max_dy", "interval")
        try:
            return jsonify(hid.update_config({k: p[k] for k in keys if k in p}))
        except (ValueError, TypeError) as exc:
            return jsonify({"error": str(exc)}), 400
    return jsonify(hid.get_config())


@app.route("/api/hid/state")
def hid_state():
    if not HID_AVAILABLE:
        return jsonify({"error": "HID 模块不可用"}), 503
    try:
        state = hid.state()
        return jsonify(state)
    except Exception as exc:
        print(f"[hid-state] failed: {type(exc).__name__}: {exc}", flush=True)
        return jsonify({"error": str(exc)}), 502


@app.route("/api/hid/move", methods=["POST"])
def hid_move():
    """手动相对移动：{"dx": n, "dy": n, "wheel": n}"""
    if not HID_AVAILABLE:
        return jsonify({"error": "HID 模块不可用"}), 503
    p = request.get_json(silent=True) or {}
    try:
        dx, dy = int(p.get("dx", 0)), int(p.get("dy", 0))
        wheel = int(p.get("wheel", 0))
    except (ValueError, TypeError):
        return jsonify({"error": "dx/dy/wheel 必须是整数"}), 400
    if not (-10000 < dx < 10000 and -10000 < dy < 10000):
        return jsonify({"error": "位移超出安全范围"}), 400
    print(f"[hid-api] manual move dx={dx} dy={dy} wheel={wheel} pid={os.getpid()}", flush=True)
    hid.move(dx, dy, wheel)
    return jsonify({"ok": True, "dx": dx, "dy": dy, "wheel": wheel})


@app.route("/api/hid/click", methods=["POST"])
def hid_click():
    """手动点击：{"btn": 0|1|2, "press": true|false}"""
    if not HID_AVAILABLE:
        return jsonify({"error": "HID 模块不可用"}), 503
    p = request.get_json(silent=True) or {}
    btn = int(p.get("btn", 0))
    if btn not in (0, 1, 2):
        return jsonify({"error": "btn 必须是 0/1/2"}), 400
    hid.click(btn, bool(p.get("press", True)))
    return jsonify({"ok": True, "btn": btn, "press": bool(p.get("press", True))})


@app.route("/api/hid/stats")
def hid_stats():
    if not HID_AVAILABLE:
        return jsonify({"error": "HID 模块不可用"}), 503
    return jsonify(hid.get_stats())


# ---------- 录屏保存：开始 / 停止 / 状态 / 文件列表 / 下载 ----------
@app.route("/api/record/start", methods=["POST"])
def record_start():
    p = request.get_json(silent=True) or {}
    # 用实测帧率做标称帧率：抓屏跑不到目标帧率时，视频才不会比真实时间快
    measured = int(round(stream.stats().get("fps") or 0))
    fps = p.get("fps") or (measured if measured >= 5 else stream.fps)
    result = recorder.start(fps=fps, prefix="screen",
                            timestamp=p.get("timestamp", True))
    if result.get("ok"):
        _start_session_log()
        result["log_file"] = str(_session_log["path"]) if _session_log["path"] else None
    return jsonify(result), (200 if result.get("ok") else 409)


@app.route("/api/record/stop", methods=["POST"])
def record_stop():
    result = recorder.stop()
    log_path = _stop_session_log()
    if log_path is not None:
        result["log_file"] = str(log_path)
    return jsonify(result), (200 if result.get("ok") else 409)


@app.route("/api/record/status")
def record_status():
    return jsonify(recorder.status())


@app.route("/api/record/list")
def record_list():
    items = []
    meta_dir = recorder.out_dir / ".meta"
    try:
        for f in sorted(recorder.out_dir.glob("*.mp4"),
                        key=lambda x: x.stat().st_mtime, reverse=True):
            st = f.stat()
            item = {
                "name": f.name,
                "size_mb": round(st.st_size / 1048576, 2),
                "mtime": int(st.st_mtime),
                "start_time": None,
                "end_time": None,
                "duration_sec": None,
            }
            meta = meta_dir / f"{f.name}.json"
            if meta.is_file():
                try:
                    data = json.loads(meta.read_text(encoding="utf-8"))
                    item["start_time"] = data.get("start_time")
                    item["end_time"] = data.get("end_time")
                    item["duration_sec"] = data.get("duration_sec")
                except (OSError, ValueError):
                    pass
            items.append(item)
    except OSError:
        pass
    return jsonify({"dir": str(recorder.out_dir), "files": items[:50]})


@app.route("/api/record/download/<path:name>")
def record_download(name: str):
    """下载录制文件（限制在 recordings 目录内，防路径穿越）。"""
    from flask import send_from_directory

    target = (recorder.out_dir / name).resolve()
    if not str(target).startswith(str(recorder.out_dir.resolve())) or not target.is_file():
        return jsonify({"error": "文件不存在"}), 404
    return send_from_directory(recorder.out_dir, target.name, as_attachment=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="实时屏幕推流（不保存文件）")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--host", default="127.0.0.1", help="默认仅本机可访问")
    args = parser.parse_args()
    print(f"实时屏幕流已启动: http://{args.host}:{args.port}")
    app.run(host=args.host, port=args.port, threaded=True, use_reloader=False)
