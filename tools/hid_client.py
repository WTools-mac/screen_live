"""通用 HID 桥 HTTP 客户端。

把鼠标/键盘控制接口封装成可配置 URL 的客户端库。
用途：云台控制、展示屏光标、自动化测试、无障碍辅助等非游戏场景。

接口协议（从 HID 桥控制台页面提取）：
  GET /move?dx=<int>&dy=<int>&wheel=<int>   相对移动鼠标 / 滚轮
  GET /click?btn=<0|1|2>&press=<0|1>       按下/松开鼠标键
  GET /key?code=<hex>&mod=<int>            按键
  GET /type?t=<text>                       输入文本
  GET /state                               连接状态
  GET /ble                                 BLE 状态

注意：设备 WebServer 串行处理连接，客户端内部用单线程队列保证请求有序。
"""

from __future__ import annotations

import json
import queue
import threading
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, asdict
from typing import Any


@dataclass
class HIDConfig:
    """可通过网络/文件更新的运行时配置。"""
    base_url: str = "http://192.168.10.106"
    timeout: float = 2.0
    max_dx: int = 127          # 单次移动上限，超出拆分
    max_dy: int = 127
    interval: float = 0.03     # 请求最小间隔（秒）

    def validate(self) -> None:
        if not self.base_url.startswith(("http://", "https://")):
            raise ValueError("base_url 必须以 http:// 或 https:// 开头")
        if self.timeout <= 0 or self.interval < 0:
            raise ValueError("timeout / interval 不合法")
        if self.max_dx < 1 or self.max_dy < 1:
            raise ValueError("max_dx / max_dy 必须 >= 1")


class HIDClient:
    """线程安全、串行请求的 HID 桥客户端。"""

    def __init__(self, config: HIDConfig | None = None) -> None:
        self.config = config or HIDConfig()
        self.config.validate()
        self._queue: queue.Queue[tuple[str, dict[str, Any]]] = queue.Queue()
        self._worker = threading.Thread(target=self._run, daemon=True, name="hid-client")
        self._worker.start()
        self._lock = threading.Lock()
        self._last_send = 0.0
        self.stats = {"sent": 0, "failed": 0, "last_error": ""}

    # ---------- 配置（可被网络接口调用） ----------
    def update_config(self, payload: dict) -> dict:
        with self._lock:
            for key in ("base_url", "timeout", "max_dx", "max_dy", "interval"):
                if key in payload:
                    setattr(self.config, key, type(getattr(self.config, key))(payload[key]))
            self.config.validate()
            return asdict(self.config)

    def get_config(self) -> dict:
        with self._lock:
            return asdict(self.config)

    # ---------- 公开操作 ----------
    def move(self, dx: int, dy: int, wheel: int = 0) -> None:
        """相对移动，超出单次上限自动拆分。"""
        dx, dy = int(dx), int(dy)
        with self._lock:
            mx, my = self.config.max_dx, self.config.max_dy
        # 拆分大位移
        while dx != 0 or dy != 0:
            step_x = max(-mx, min(mx, dx))
            step_y = max(-my, min(my, dy))
            self._enqueue("/move", {"dx": step_x, "dy": step_y, "wheel": 0})
            dx -= step_x
            dy -= step_y
        if wheel:
            self._enqueue("/move", {"dx": 0, "dy": 0, "wheel": int(wheel)})

    def click(self, btn: int, press: bool) -> None:
        self._enqueue("/click", {"btn": int(btn), "press": 1 if press else 0})

    def key(self, code: int, mod: int = 0) -> None:
        self._enqueue("/key", {"code": code, "mod": int(mod)})

    def type_text(self, text: str) -> None:
        self._enqueue("/type", {"t": text})

    def state(self) -> dict:
        """同步查询状态（不走队列）。"""
        return self._get("/state")

    def ble(self) -> dict:
        return self._get("/ble")

    def get_stats(self) -> dict:
        with self._lock:
            return dict(self.stats)

    def cancel_pending_moves(self) -> int:
        """丢弃队列中尚未发送的 /move 请求，保留其他请求顺序。"""
        kept: list[tuple[str, dict[str, Any]]] = []
        removed = 0
        while True:
            try:
                item = self._queue.get_nowait()
            except queue.Empty:
                break
            self._queue.task_done()
            if item[0] == "/move":
                removed += 1
            else:
                kept.append(item)
        for item in kept:
            self._queue.put(item)
        return removed

    # ---------- 内部 ----------
    def _enqueue(self, path: str, params: dict[str, Any]) -> None:
        self._queue.put((path, params))

    def _run(self) -> None:
        import time
        while True:
            path, params = self._queue.get()
            try:
                with self._lock:
                    interval = self.config.interval
                wait = interval - (time.monotonic() - self._last_send)
                if wait > 0:
                    time.sleep(wait)
                self._get(path, params)
                self._last_send = time.monotonic()
            except Exception as exc:
                with self._lock:
                    self.stats["failed"] += 1
                    self.stats["last_error"] = f"{type(exc).__name__}: {exc}"
            finally:
                self._queue.task_done()

    def _get(self, path: str, params: dict[str, Any] | None = None) -> dict:
        with self._lock:
            base = self.config.base_url.rstrip("/")
            timeout = self.config.timeout
        url = base + path
        if params:
            url += "?" + urllib.parse.urlencode(params)
        req = urllib.request.Request(url, headers={"User-Agent": "hid-client/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace").strip()
            with self._lock:
                self.stats["sent"] += 1
            try:
                return json.loads(raw)
            except json.JSONDecodeError:
                return {"raw": raw}

    def close(self) -> None:
        self._queue.join()


# ---------- 命令行演示：非游戏场景的光标控制 ----------
if __name__ == "__main__":
    import argparse
    import time

    p = argparse.ArgumentParser(description="HID 桥客户端（非游戏自动化）")
    p.add_argument("--url", default="http://192.168.10.106", help="HID 桥地址，可配置")
    p.add_argument("--demo", action="store_true", help="画一个方形轨迹演示")
    args = p.parse_args()

    client = HIDClient(HIDConfig(base_url=args.url))
    print("config:", client.get_config())
    print("state:", client.state())
    if args.demo:
        print("画方形轨迹（Ctrl+C 停止）…")
        for _ in range(3):
            for dx, dy in [(40, 0), (0, 30), (-40, 0), (0, -30)]:
                client.move(dx, dy)
                time.sleep(0.15)
        client.close()
        print("done, stats:", client.get_stats())
