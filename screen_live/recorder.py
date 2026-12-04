"""屏幕录制：把实时流按需写入视频文件。

设计要点
- write() 只把帧塞进队列，真正的编码/落盘在独立线程里做，不阻塞抓屏线程。
- 队列满时丢弃最旧的帧并计数，保证推流帧率不受磁盘速度影响。
- 编码优先 H.264（libx264，浏览器可直接播放），失败则回退 mp4v。
- 按真实时间戳补重复帧，保证视频时长与实际录制时长一致（帧率抖动不会让视频变快/变慢）。
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

try:
    import imageio_ffmpeg
except Exception:  # 没装就只用 OpenCV 编码
    imageio_ffmpeg = None


def fmt_time(ts: float) -> str | None:
    """epoch 秒 -> 'YYYY-MM-DD HH:MM:SS.mmm'（本地时间，精确到毫秒）。"""
    if not ts:
        return None
    ms = int(round((ts % 1) * 1000))
    if ms >= 1000:      # 四舍五入到整秒的边界情况
        ts += 1
        ms -= 1000
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(ts)) + f".{ms:03d}"


def _ffmpeg_exe() -> str | None:
    """找 ffmpeg：imageio-ffmpeg 自带的 > 同目录 binaries > PATH。

    imageio_ffmpeg.get_ffmpeg_exe() 内部有 lru_cache，一次探测失败（比如杀软
    拦了一次子进程）就会永久报 "No ffmpeg exe could be found"，所以这里自己再兜一层。
    """
    if imageio_ffmpeg is not None:
        try:
            return imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            pass
        try:
            from pathlib import Path as _P
            base = _P(__import__("imageio_ffmpeg").__file__).parent / "binaries"
            for cand in sorted(base.glob("ffmpeg*.exe")):
                if cand.is_file():
                    return str(cand)
        except Exception:
            pass
    return shutil.which("ffmpeg")


def file_stamp(ts: float) -> str:
    """epoch 秒 -> 'YYYYMMDD_HHMMSS_mmm'（精确到毫秒），直接用于文件名。

    用 round 而不是 int 截断：epoch 是浮点数，直接截断会偶尔少 1 毫秒。
    """
    if not ts:
        return ""
    sec = int(ts)
    ms = int(round((ts - sec) * 1000.0))
    if ms >= 1000:          # 四舍五入进位到下一秒
        sec += 1
        ms -= 1000
    return time.strftime("%Y%m%d_%H%M%S", time.localtime(sec)) + f"_{ms:03d}"


class Recorder:
    """按需录制，支持开始 / 停止 / 状态查询。"""

    def __init__(self, out_dir: str | Path | None = None) -> None:
        self.out_dir = Path(out_dir or (Path(__file__).parent / "recordings"))
        self._lock = threading.RLock()
        self._cond = threading.Condition(self._lock)

        self._queue: deque[tuple[np.ndarray, float]] = deque()
        self._thread: threading.Thread | None = None
        self._active = False

        self.state = "idle"          # idle | recording | stopping
        self.prefix = "screen"
        self.renamed = False
        self.fps = 30
        self.encoder = ""            # h264 | mp4v
        self.path: Path | None = None
        self._proc: subprocess.Popen | None = None
        self._vwriter: cv2.VideoWriter | None = None
        self._size: tuple[int, int] | None = None
        self._restarted = False

        self.frames = 0
        self.dropped = 0
        self.started_at = 0.0
        self.stopped_at = 0.0
        self.error = ""
        self.max_queue = 24
        self.timestamp = True        # 画面左上角叠加时间（精确到秒）

    # ---------- 对外 ----------
    def start(self, fps: int | None = None, prefix: str = "screen",
              timestamp: bool | None = None) -> dict:
        with self._lock:
            if self.state != "idle":
                return {"ok": False, "error": f"已在录制中（{self.state}）", **self.status()}

            self.out_dir.mkdir(parents=True, exist_ok=True)
            # 开始时先用开始时间命名；停止后会追加结束时间再重命名
            started = time.time()
            self.prefix = prefix
            self.renamed = False
            self.path = self.out_dir / f"{prefix}_{file_stamp(started)}.mp4"
            self.fps = int(np.clip(fps or 30, 1, 60))
            if timestamp is not None:
                self.timestamp = bool(timestamp)
            self.encoder = ""
            self._proc = None
            self._vwriter = None
            self._size = None
            self._restarted = False
            self.frames = 0
            self.dropped = 0
            self.error = ""
            self.started_at = time.time()
            self.stopped_at = 0.0
            self._queue.clear()
            self._active = True
            self.state = "recording"
            self._thread = threading.Thread(target=self._writer_loop, daemon=True, name="recorder")
            self._thread.start()
            return {"ok": True, **self.status()}

    def write(self, frame_bgr: np.ndarray) -> None:
        """抓屏线程调用：只入队，不落盘。"""
        if not self._active:
            return
        with self._lock:
            if len(self._queue) >= self.max_queue:
                self._queue.popleft()
                self.dropped += 1
            self._queue.append((frame_bgr, time.perf_counter(), time.time()))
            self._cond.notify()

    def stop(self) -> dict:
        with self._lock:
            if self.state == "idle":
                return {"ok": False, "error": "当前没有在录制", **self.status()}
            self.state = "stopping"
            self._active = False
            self.stopped_at = time.time()
            self._cond.notify_all()
            thread = self._thread

        if thread is not None:
            thread.join(timeout=max(10.0, self.max_queue / max(self.fps, 1) + 5))
        with self._lock:
            self.state = "idle"
            self._thread = None
            self._rename_with_end()
            self._write_meta()
            result = {"ok": True, **self.status()}
            result["size_mb"] = self._file_size_mb()
            return result

    def status(self) -> dict:
        with self._lock:
            elapsed = 0.0
            if self.started_at:
                end = self.stopped_at or time.time()
                elapsed = max(0.0, end - self.started_at)
            return {
                "state": self.state,
                "fps": self.fps,
                "encoder": self.encoder,
                "frames": self.frames,
                "dropped": self.dropped,
                "elapsed": round(elapsed, 3),
                "start_time": fmt_time(self.started_at),
                "end_time": fmt_time(self.stopped_at) if self.stopped_at else None,
                "file": self.path.name if self.path else None,
                "path": str(self.path) if self.path else None,
                "size_mb": self._file_size_mb(),
                "error": self.error,
                "timestamp": self.timestamp,
            }

    # ---------- 内部 ----------
    def _rename_with_end(self) -> None:
        """把结束时间追加到文件名：start_ms-end_ms，两段都精确到毫秒。

        Windows 上文件句柄有时会晚一拍释放，rename 会短暂抛 OSError，
        所以用 os.replace + 重试，而不是只试一次就放弃。
        """
        if not self.path or self.renamed or not self.started_at or not self.stopped_at:
            return
        suffix = self.path.suffix
        target = self.path.with_name(
            f"{self.prefix}_{file_stamp(self.started_at)}-{file_stamp(self.stopped_at)}{suffix}")
        if target == self.path:
            self.renamed = True
            return
        last_exc: OSError | None = None
        for _ in range(12):          # 最多约 1.8 秒
            try:
                os.replace(str(self.path), str(target))
                self.path = target
                self.renamed = True
                print(f"[record] 已重命名: {target.name}", flush=True)
                return
            except OSError as exc:
                last_exc = exc
                time.sleep(0.15)
        print(f"[record] 视频重命名失败: {last_exc}", flush=True)

    def _write_meta(self) -> None:
        """把开始/结束时间等元信息写成 sidecar JSON，方便事后查对。"""
        if not self.path or not self.started_at:
            return
        meta_dir = self.out_dir / ".meta"
        try:
            meta_dir.mkdir(parents=True, exist_ok=True)
            data = {
                "file": self.path.name,
                "start_time": fmt_time(self.started_at),
                "end_time": fmt_time(self.stopped_at),
                "duration_sec": round((self.stopped_at or 0) - self.started_at, 3),
                "fps": self.fps,
                "encoder": self.encoder,
                "frames": self.frames,
                "dropped": self.dropped,
                "size_mb": self._file_size_mb(),
            }
            (meta_dir / f"{self.path.name}.json").write_text(
                json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        except OSError as exc:
            print(f"[record] 写入元信息失败: {exc}", flush=True)

    def _file_size_mb(self) -> float:
        try:
            if self.path and self.path.exists():
                return round(self.path.stat().st_size / 1048576, 2)
        except OSError:
            pass
        return 0.0

    def _init_encoder(self, w: int, h: int) -> None:
        w -= w % 2
        h -= h % 2
        self._size = (w, h)

        exe = _ffmpeg_exe()
        if exe:
            try:
                cmd = [
                    exe, "-y", "-loglevel", "error",
                    "-f", "rawvideo", "-pix_fmt", "bgr24",
                    "-s", f"{w}x{h}", "-r", str(self.fps), "-i", "-",
                    "-an", "-c:v", "libx264", "-preset", "veryfast",
                    "-crf", "23", "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart",
                    str(self.path),
                ]
                self._proc = subprocess.Popen(
                    cmd, stdin=subprocess.PIPE,
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                )
                self.encoder = "h264"
                return
            except Exception as exc:
                self._proc = None
                print(f"[record] H.264 不可用，回退 mp4v: {type(exc).__name__}: {exc}", flush=True)

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(self.path), fourcc, float(self.fps), (w, h))
        if not writer.isOpened():
            raise RuntimeError("无法创建视频文件（mp4v 编码器不可用）")
        self._vwriter = writer
        self.encoder = "mp4v"

    def _stamp(self, frame: np.ndarray, wall: float) -> np.ndarray:
        """在画面左上角叠加录制时间（精确到秒）。返回新数组，不改原帧。"""
        out = frame.copy()
        h, w = out.shape[:2]
        scale = max(0.55, w / 1920.0)
        fs = 0.85 * scale
        thick = max(1, int(round(2 * scale)))
        text = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(wall))
        (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fs, thick)
        pad = int(8 * scale)
        x, y = int(14 * scale), int(14 * scale) + th
        cv2.rectangle(out, (x - pad, y - th - pad), (x + tw + pad, y + base + pad), (0, 0, 0), -1)
        cv2.putText(out, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), thick, cv2.LINE_AA)
        return out

    def _encode(self, frame: np.ndarray, wall: float | None = None) -> None:
        if self._size is None:
            self._init_encoder(frame.shape[1], frame.shape[0])
        w, h = self._size
        if frame.shape[1] != w or frame.shape[0] != h:
            frame = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
        if self.timestamp and wall is not None:
            frame = self._stamp(frame, wall)

        if self._proc is not None:
            data = np.ascontiguousarray(frame, dtype=np.uint8).tobytes()
            try:
                self._proc.stdin.write(data)
            except (BrokenPipeError, OSError):
                # ffmpeg 偶尔启动即退出（杀软扫描可执行文件时会这样）。
                # 只有在一帧都还没写进去的时候才安全重建，否则直接报错。
                if self.frames == 0 and not self._restarted:
                    self._restarted = True
                    self._proc = None
                    print("[record] ffmpeg 启动失败，重建编码器", flush=True)
                    self._init_encoder(w, h)
                    if self._proc is not None:
                        self._proc.stdin.write(data)
                    elif self._vwriter is not None:
                        self._vwriter.write(frame)
                    else:
                        raise
                else:
                    raise
        elif self._vwriter is not None:
            self._vwriter.write(frame)
        self.frames += 1

    def _writer_loop(self) -> None:
        t0 = 0.0
        written = 0
        last: np.ndarray | None = None
        last_wall = 0.0
        try:
            while True:
                with self._lock:
                    while not self._queue and self._active:
                        self._cond.wait(timeout=0.2)
                    if not self._queue:
                        if not self._active:
                            break
                        continue
                    frame, ts, wall = self._queue.popleft()

                if last is None:
                    t0 = ts
                    self._encode(frame, wall)
                    written = 1
                    last, last_wall = frame, wall
                    continue

                # 用累计时间对齐补重复帧：抓屏跑不到标称帧率时，
                # 输出帧数仍与真实时长匹配，视频不会变快/变慢。
                expected = int(round((ts - t0) * self.fps))
                gap = min(expected - written, self.fps)  # 单个间隔最多补 1 秒，防卡顿后狂补
                gap = max(0, gap)
                for i in range(gap):
                    # 重复帧的显示时间按间隔线性插值，秒级时间戳不会跳
                    self._encode(last, last_wall + (wall - last_wall) * (i + 1) / (gap + 1))
                    written += 1
                self._encode(frame, wall)
                written += 1
                last, last_wall = frame, wall
        except Exception as exc:
            with self._lock:
                self.error = f"{type(exc).__name__}: {exc}"
            print(f"[record] writer error: {self.error}", flush=True)
        finally:
            self._close_encoder()

    def _close_encoder(self) -> None:
        if self._proc is not None:
            try:
                self._proc.stdin.close()
            except Exception:
                pass
            try:
                self._proc.wait(timeout=20)
            except Exception:
                self._proc.kill()
            self._proc = None
        if self._vwriter is not None:
            self._vwriter.release()
            self._vwriter = None


recorder = Recorder()
