
"""Fleet Monitoring Dashboard - Local Laptop Server."""

from __future__ import annotations

import base64
import os
import time
import uuid
import threading
from datetime import datetime
from flask import (
    Flask, jsonify, render_template, request,
    send_from_directory, Response
)

BASE = os.path.dirname(os.path.abspath(__file__))
SNAPSHOTS_DIR = os.path.join(BASE, "snapshots")
os.makedirs(SNAPSHOTS_DIR, exist_ok=True)

app = Flask(__name__, template_folder=os.path.join(BASE, "templates"))
app.config["TEMPLATES_AUTO_RELOAD"] = True
app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 * 1024

vehicles = {}
events = []
sessions = {}
live_frames = {}

mobile_alert = {
    "id": "",
    "level": "GREEN"
}

last_mobile_alert = 0.0

data_lock = threading.RLock()
frame_lock = threading.Lock()


def safe_id(value):
    value = str(value or "default")
    return "".join(
        c for c in value if c.isalnum() or c in "-_"
    )[:100] or "default"


def save_snapshot(data, filename):
    if not data:
        return None

    try:
        img = base64.b64decode(data, validate=True)

        if not img.startswith(b"\xff\xd8"):
            return None

        path = os.path.join(SNAPSHOTS_DIR, filename)

        with open(path, "wb") as f:
            f.write(img)

        return f"/snapshots/{filename}"

    except Exception as exc:
        print(f"[SNAPSHOT ERROR] {exc}")
        return None


def fleet_data():
    now = time.time()

    with data_lock:
        views = []

        for v in vehicles.values():
            item = dict(v)

            elapsed = now - item.get(
                "last_seen_epoch", 0
            )

            session = sessions.get(
                item["session_id"], {}
            )

            item["offline"] = (
                elapsed > 10
                or session.get("active") is False
            )

            item["elapsed_s"] = int(elapsed)
            views.append(item)

        priority = {
            "RED": 0, "YELLOW": 1, "GREEN": 2
        }

        views.sort(
            key=lambda x: (
                x["offline"],
                priority.get(x["safety_level"], 3),
                x["session_id"]
            )
        )

        return {
            "vehicles": views,
            "events": list(events[:50]),
            "total_vehicles": len(views),
            "active_vehicles": sum(
                not v["offline"] for v in views
            ),
            "critical_alerts": sum(
                not v["offline"]
                and v["safety_level"] == "RED"
                for v in views
            ),
            "server_time": datetime.now().strftime(
                "%Y-%m-%d %H:%M:%S"
            )
        }

@app.before_request
def restrict_remote_access():
    if request.remote_addr != "127.0.0.1":
        if request.path not in (
            "/mobile-alert",
            "/api/mobile-alert"
        ):
            return "Local access only", 403


@app.route("/mobile-alert")
def mobile_alert_page():
    return render_template("mobile_alert.html")


@app.route("/api/mobile-alert")
def mobile_alert_status():
    with data_lock:
        return jsonify(dict(mobile_alert))

@app.route("/")
def index():
    return render_template("dashboard.html")


@app.route("/api/fleet")
def api_fleet():
    return jsonify(fleet_data())


@app.route("/api/session/start", methods=["POST"])
def session_start():
    data = request.get_json(silent=True) or {}
    sid = safe_id(data.get("session_id"))

    with data_lock:
        sessions[sid] = {
            "active": True,
            "started_at": datetime.now().isoformat()
        }

        vehicles[sid] = {
            "session_id": sid,
            "driver_name": data.get(
                "driver_name", "Laptop Test"
            ),
            "safety_level": "GREEN",
            "safety_label": "ATTENTIVE",
            "safety_reason": "NORMAL",
            "state": "NORMAL",
            "message": "Session started",
            "zone": "FORWARD",
            "identity_state": "OFF",
            "perclos": 0.0,
            "closure_s": 0.0,
            "fps": 0.0,
            "snapshot_url": None,
            "last_seen_epoch": time.time(),
            "last_updated": datetime.now().strftime(
                "%H:%M:%S"
            )
        }

    with frame_lock:
        live_frames.pop(sid, None)

    return jsonify({"ok": True, "session_id": sid})


@app.route("/api/session/end", methods=["POST"])
def session_end():
    data = request.get_json(silent=True) or {}
    sid = safe_id(data.get("session_id"))

    with data_lock:
        if sid in sessions:
            sessions[sid]["active"] = False

        if sid in vehicles:
            vehicles[sid]["message"] = "Session ended"

    with frame_lock:
        live_frames.pop(sid, None)

    return jsonify({"ok": True})


@app.route("/api/status", methods=["POST"])
def status():
    data = request.get_json(silent=True) or {}
    sid = safe_id(data.get("session_id"))

    with data_lock:
        previous = vehicles.get(sid, {})

        vehicles[sid] = {
            "session_id": sid,
            "safety_level": data.get(
                "safety_level", "GREEN"
            ),
            "safety_label": data.get(
                "safety_label", "ATTENTIVE"
            ),
            "safety_reason": data.get(
                "safety_reason", "NORMAL"
            ),
            "state": data.get("state", "NORMAL"),
            "message": data.get("message", ""),
            "zone": data.get("zone", "FORWARD"),
            "driver_name": data.get(
                "driver_name",
                previous.get("driver_name", "Driver")
            ),
            "identity_state": data.get(
                "identity_state", "OFF"
            ),
            "perclos": float(
                data.get("perclos") or 0
            ),
            "closure_s": float(
                data.get("closure_seconds")
                or data.get("closure_s") or 0
            ),
            "fps": float(data.get("fps") or 0),
            "blink_rate": data.get("blink_rate", 0),
            "gps": data.get("gps", {}),
            "snapshot_url": previous.get("snapshot_url"),
            "last_seen_epoch": time.time(),
            "last_updated": datetime.now().strftime(
                "%H:%M:%S"
            )
        }

    return jsonify({"ok": True})


@app.route("/api/event", methods=["POST"])
def event():
        
    global last_mobile_alert
    data = request.get_json(silent=True) or {}
    sid = safe_id(data.get("session_id"))
    eid = safe_id(
        data.get("event_id") or uuid.uuid4().hex
    )

    snapshot_url = save_snapshot(
        data.get("snapshot_jpeg_base64"),
        f"{eid}.jpg"
    )

    with data_lock:
        previous = vehicles.get(sid, {})

        item = {
            "event_id": eid,
            "session_id": sid,
            "timestamp": data.get("timestamp")
            or datetime.now().isoformat(),
            "event": data.get("event", "ALERT"),
            "severity": data.get(
                "severity", "warning"
            ).lower(),
            "safety_level": data.get(
                "safety_level", "YELLOW"
            ),
            "message": data.get("message", ""),
            "driver_name": data.get(
                "driver_name",
                previous.get("driver_name", "Driver")
            ),
            "perclos": float(
                data.get("perclos") or 0
            ),
            "closure_s": float(
                data.get("closure_seconds")
                or data.get("closure_s") or 0
            ),
            "snapshot_url": snapshot_url
        }

        events.insert(0, item)
        del events[500:]

        now = time.monotonic()

        if item["safety_level"] in ("YELLOW", "RED"):
            if now - last_mobile_alert >= 10:
                mobile_alert["id"] = uuid.uuid4().hex
                mobile_alert["level"] = item["safety_level"]
                last_mobile_alert = now
    print(
        f"[FLEET EVENT] {sid} | "
        f"{item['severity'].upper()} | "
        f"{item['event']}"
    )

    return jsonify({"ok": True, "event_id": eid})


# Receive continuous JPEG video frames
@app.route("/api/frame/<session_id>", methods=["POST"])
def receive_frame(session_id):
    if request.remote_addr != "127.0.0.1":
        return jsonify({"ok": False}), 403

    sid = safe_id(session_id)
    frame = request.get_data()

    if (
        not frame
        or len(frame) > 500000
        or not frame.startswith(b"\xff\xd8")
    ):
        return jsonify({"ok": False}), 400

    with data_lock:
        if not sessions.get(sid, {}).get("active"):
            return jsonify({"ok": False}), 409

        with frame_lock:
            live_frames[sid] = (frame, time.monotonic())

    return jsonify({"ok": True})


# Continuous MJPEG video stream
@app.route("/video_feed/<session_id>")
def video_feed(session_id):
    if request.remote_addr != "127.0.0.1":
        return "Local access only", 403

    sid = safe_id(session_id)

    def generate():
        previous = None
        started = time.monotonic()

        while True:
            with data_lock:
                active = sessions.get(
                    sid, {}
                ).get("active", False)

            if not active:
                break

            with frame_lock:
                packet = live_frames.get(sid)

            if packet:
                frame, received = packet

                if time.monotonic() - received > 5:
                    break

                if packet is not previous:
                    previous = packet

                    yield (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n"
                        b"Content-Length: "
                        + str(len(frame)).encode()
                        + b"\r\n\r\n"
                        + frame
                        + b"\r\n"
                    )

            elif time.monotonic() - started > 5:
                break

            time.sleep(0.025)

    return Response(
        generate(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-store"}
    )


@app.route("/snapshots/<path:filename>")
def serve_snapshot(filename):
    return send_from_directory(
        SNAPSHOTS_DIR, filename
    )


if __name__ == "__main__":
    print("=" * 50)
    print("  FLEET MONITORING DASHBOARD")
    print("  Live Video Streaming Enabled")
    print("  http://127.0.0.1:5000")
    print("=" * 50)

    app.run(
        host="0.0.0.0",
        port=5000,
        debug=False,
        threaded=True
    )
