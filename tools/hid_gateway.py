"""HID 客户端的 HTTP 配置网关。

让你可以通过网络读写 HID 桥地址、移动参数、触发区域等配置，
并提供非游戏场景的光标控制接口（云台 / 展示屏 / 自动化测试）。

启动：python hid_gateway.py --port 8766
"""

from __future__ import annotations

import argparse
import time

from flask import Flask, jsonify, request

from hid_client import HIDClient, HIDConfig

app = Flask(__name__)

# 运行时配置：HID 地址 + 通用光标控制参数（非游戏用途）
runtime = {
    "enabled": False,          # 默认关闭，需显式开启
    "move_speed": 1.0,         # 位移倍率 0.1 - 5.0
    "region": {"x1": 0, "y1": 0, "x2": 1920, "y2": 1080},  # 通用触发区域
    "max_step": 127,
    "interval": 0.03,
}

client = HIDClient(HIDConfig())


@app.route("/config", methods=["GET", "POST"])
def config():
    if request.method == "POST":
        p = request.get_json(silent=True) or {}
        hid_keys = ("base_url", "timeout", "max_dx", "max_dy", "interval")
        if any(k in p for k in hid_keys):
            client.update_config({k: p[k] for k in hid_keys if k in p})
        for key in ("enabled", "move_speed", "max_step", "interval"):
            if key in p:
                runtime[key] = type(runtime[key])(p[key])
        if "region" in p:
            r = p["region"]
            for k in ("x1", "y1", "x2", "y2"):
                if k in r:
                    runtime["region"][k] = int(r[k])
        if "max_step" in p:
            client.update_config({"max_dx": runtime["max_step"],
                                  "max_dy": runtime["max_step"]})
    return jsonify({
        "hid": client.get_config(),
        "runtime": runtime,
        "stats": client.get_stats(),
    })


@app.route("/state")
def state():
    try:
        return jsonify(client.state())
    except Exception as exc:
        return jsonify({"error": str(exc)}), 502


@app.route("/ble")
def ble():
    try:
        return jsonify(client.ble())
    except Exception as exc:
        return jsonify({"error": str(exc)}), 502


@app.route("/cursor", methods=["POST"])
def cursor():
    """通用光标控制：把坐标映射到触发区域内（非游戏场景）。

    body: {"target": [x, y], "origin": [x, y]} 或 {"dx": n, "dy": n}
    """
    if not runtime["enabled"]:
        return jsonify({"error": "未启用，请 POST /config {\"enabled\": true}"}), 403
    p = request.get_json(silent=True) or {}
    speed = max(0.1, min(5.0, float(runtime["move_speed"])))

    if "dx" in p and "dy" in p:
        dx, dy = int(p["dx"]), int(p["dy"])
    elif "target" in p and "origin" in p:
        tx, ty = p["target"]
        ox, oy = p["origin"]
        dx, dy = int(tx) - int(ox), int(ty) - int(oy)
    else:
        return jsonify({"error": "需要 dx/dy 或 target/origin"}), 400

    if not (-10000 < dx < 10000 and -10000 < dy < 10000):
        return jsonify({"error": "位移超出安全范围"}), 400

    client.move(int(dx * speed), int(dy * speed))
    return jsonify({"ok": True, "dx": dx, "dy": dy, "speed": speed})


@app.route("/stats")
def stats():
    return jsonify(client.get_stats())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8766)
    ap.add_argument("--host", default="127.0.0.1")
    args = ap.parse_args()
    print(f"HID 配置网关: http://{args.host}:{args.port}")
    app.run(host=args.host, port=args.port, threaded=True, use_reloader=False)
