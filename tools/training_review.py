"""训练复盘工具（非游戏自动化）。

统计你自己的瞄准/射击表现数据，用于练习复盘：
  - 手动标记射击事件（按键或 HTTP 调用）
  - 记录命中 / 未命中 / 爆头结果
  - 统计反应时间、命中率、爆头率、随时间变化趋势
  - 数据本地保存为 JSON，随时导出

不控制鼠标、不读取游戏内存、不代用户瞄准 —— 只做数据统计。
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from collections import deque
from pathlib import Path

from flask import Flask, jsonify, request

app = Flask(__name__)

DATA_FILE = Path(__file__).parent / "training_data.json"
LOCK = threading.Lock()

# 运行时配置（可网络更新）
settings = {
    "session_name": "默认训练",
    "auto_save": True,
    "max_events": 1000,
    "target_zone": {"x1": 0, "y1": 0, "x2": 1920, "y2": 1080},
}

events: deque[dict] = deque(maxlen=settings["max_events"])
session_start = time.time()


def save() -> None:
    if not settings["auto_save"]:
        return
    with LOCK:
        data = {
            "settings": settings,
            "session_start": session_start,
            "events": list(events),
        }
    DATA_FILE.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def load() -> None:
    global session_start
    if DATA_FILE.exists():
        try:
            data = json.loads(DATA_FILE.read_text(encoding="utf-8"))
            settings.update(data.get("settings", {}))
            events.clear()
            events.extend(data.get("events", []))
            session_start = data.get("session_start", time.time())
        except Exception as exc:
            print(f"[load] 跳过损坏数据: {exc}")


@app.route("/config", methods=["GET", "POST"])
def config():
    if request.method == "POST":
        p = request.get_json(silent=True) or {}
        for k in ("session_name", "auto_save", "max_events"):
            if k in p:
                settings[k] = type(settings[k])(p[k])
        if "target_zone" in p:
            for k in ("x1", "y1", "x2", "y2"):
                if k in p["target_zone"]:
                    settings["target_zone"][k] = int(p["target_zone"][k])
        save()
    return jsonify(settings)


@app.route("/mark", methods=["POST"])
def mark():
    """标记一次射击：{"result": "hit|miss|headshot", "reaction_ms": 可选, "note": 可选}"""
    p = request.get_json(silent=True) or {}
    result = p.get("result", "hit")
    if result not in ("hit", "miss", "headshot"):
        return jsonify({"error": "result 必须是 hit/miss/headshot"}), 400
    ev = {
        "ts": round(time.time(), 3),
        "elapsed": round(time.time() - session_start, 2),
        "result": result,
        "reaction_ms": p.get("reaction_ms"),
        "note": p.get("note", ""),
        "pos": p.get("pos"),
    }
    with LOCK:
        events.append(ev)
    save()
    return jsonify({"ok": True, "event": ev})


@app.route("/stats")
def stats():
    with LOCK:
        evs = list(events)
    total = len(evs)
    hits = sum(1 for e in evs if e["result"] in ("hit", "headshot"))
    headshots = sum(1 for e in evs if e["result"] == "headshot")
    misses = sum(1 for e in evs if e["result"] == "miss")
    reactions = [e["reaction_ms"] for e in evs if e.get("reaction_ms")]
    return jsonify({
        "session": settings["session_name"],
        "duration_s": round(time.time() - session_start, 1),
        "total": total,
        "hits": hits,
        "misses": misses,
        "headshots": headshots,
        "hit_rate": round(hits / total, 4) if total else 0,
        "headshot_rate": round(headshots / total, 4) if total else 0,
        "avg_reaction_ms": round(sum(reactions) / len(reactions), 1) if reactions else None,
        "best_reaction_ms": min(reactions) if reactions else None,
    })


@app.route("/events")
def get_events():
    limit = int(request.args.get("limit", 100))
    with LOCK:
        return jsonify(list(events)[-limit:])


@app.route("/reset", methods=["POST"])
def reset():
    global session_start
    with LOCK:
        events.clear()
        session_start = time.time()
    save()
    return jsonify({"ok": True, "message": "已开始新训练"})


@app.route("/export")
def export():
    save()
    return jsonify({"file": str(DATA_FILE), "events": len(events)})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="训练复盘统计工具")
    ap.add_argument("--port", type=int, default=8767)
    ap.add_argument("--host", default="127.0.0.1")
    args = ap.parse_args()
    load()
    print(f"训练复盘工具: http://{args.host}:{args.port}")
    app.run(host=args.host, port=args.port, threaded=True, use_reloader=False)
