
#!/usr/bin/env python3
"""Laptop DMS with voice alerts and live video streaming."""

from __future__ import annotations

import argparse
import base64
import datetime
import sys
import time
import uuid
import threading
import queue
from pathlib import Path
from urllib.parse import quote

THIS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = THIS_DIR.parent
DRIVER_MONITOR_DIR = PROJECT_ROOT / "driver_monitor"

if str(DRIVER_MONITOR_DIR) not in sys.path:
    sys.path.insert(0, str(DRIVER_MONITOR_DIR))

from dms.eyes import EyeAnalyzer
from dms.state import StateMachine
from dms.safety import SafetyAssessor
from dms.config import DMSConfig as Config
from dms.models import (
    EyeObservation,
    EyeStateEstimator,
    FaceDetector,
    HeadPoseEstimator
)
from dms.voice import VoiceWarner

import cv2
import numpy as np
import requests


def timestamp():
    return datetime.datetime.now(
        datetime.timezone.utc
    ).isoformat()


def send_dashboard_request(url, endpoint, payload):
    if not url:
        return False

    try:
        response = requests.post(
            url.rstrip("/") + endpoint,
            json=payload,
            timeout=0.5
        )

        return response.status_code == 200

    except requests.RequestException:
        return False


def encode_snapshot(frame, max_width=320, quality=70):
    h, w = frame.shape[:2]

    if w > max_width:
        scale = max_width / w

        frame = cv2.resize(
            frame,
            (int(w * scale), int(h * scale))
        )

    ok, buffer = cv2.imencode(
        ".jpg",
        frame,
        [cv2.IMWRITE_JPEG_QUALITY, quality]
    )

    if ok:
        return base64.b64encode(
            buffer.tobytes()
        ).decode("ascii")

    return ""


# Background live video sender
class LiveVideoSender:

    def __init__(self, url, vehicle_id, target_fps=12):
        self.url = (
            url.rstrip("/")
            + "/api/frame/"
            + quote(vehicle_id, safe="")
        ) if url else ""

        self.interval = 1.0 / target_fps
        self.last_frame = 0.0

        self.frames = queue.Queue(maxsize=1)
        self.stop_event = threading.Event()

        self.thread = threading.Thread(
            target=self.worker,
            daemon=True
        )

        if self.url:
            self.thread.start()

    def submit(self, frame):
        if not self.url:
            return

        now = time.monotonic()

        if now - self.last_frame < self.interval:
            return

        self.last_frame = now

        try:
            self.frames.get_nowait()
        except queue.Empty:
            pass

        try:
            self.frames.put_nowait(frame.copy())
        except queue.Full:
            pass

    def worker(self):
        with requests.Session() as session:

            while not self.stop_event.is_set():

                try:
                    frame = self.frames.get(timeout=0.2)
                except queue.Empty:
                    continue

                try:
                    h, w = frame.shape[:2]

                    if w > 480:
                        scale = 480 / w

                        frame = cv2.resize(
                            frame,
                            (480, int(h * scale))
                        )

                    ok, buffer = cv2.imencode(
                        ".jpg",
                        frame,
                        [cv2.IMWRITE_JPEG_QUALITY, 65]
                    )

                    if ok:
                        session.post(
                            self.url,
                            data=buffer.tobytes(),
                            headers={
                                "Content-Type": "image/jpeg"
                            },
                            timeout=0.5
                        )

                except requests.RequestException:
                    self.stop_event.wait(0.3)

    def shutdown(self):
        self.stop_event.set()

        if self.thread.is_alive():
            self.thread.join(timeout=2)


def main():

    parser = argparse.ArgumentParser(
        description="Laptop Driver Monitoring System"
    )

    parser.add_argument(
        "--camera-index", type=int, default=0
    )

    parser.add_argument(
        "--width", type=int, default=640
    )

    parser.add_argument(
        "--height", type=int, default=480
    )

    parser.add_argument(
        "--dashboard-url",
        default="http://127.0.0.1:5000"
    )

    parser.add_argument(
        "--vehicle-id",
        default="VEH-LAPTOP-TEST"
    )

    parser.add_argument(
        "--driver-name",
        default="Laptop Test"
    )

    parser.add_argument(
        "--headless", action="store_true"
    )

    parser.add_argument(
        "--simulate-duration",
        type=float, default=0
    )

    parser.add_argument(
        "--simulate-eyes-closed",
        action="store_true"
    )

    args = parser.parse_args()

    # Keep webcam transmission local
    if args.dashboard_url.rstrip("/") not in (
        "",
        "http://127.0.0.1:5000"
    ):
        parser.error(
            "This demo supports only the local dashboard."
        )

    models_dir = DRIVER_MONITOR_DIR / "models"

    face_model = (
        models_dir / "face_detection_yunet_2026may.onnx"
    )

    pose_model = (
        models_dir / "headpose_mobilenetv3_small.onnx"
    )

    eye_model = models_dir / "eyes_ocec_s.onnx"

    for model in (face_model, pose_model, eye_model):
        if not model.exists():
            print(f"[ERROR] Missing model: {model}")
            return

    cfg = Config()

    cfg.model_dir = models_dir
    cfg.width = args.width
    cfg.height = args.height

    cfg.eye_closed_enter = 0.30
    cfg.eye_closed_exit = 0.50
    cfg.eye_closed_seconds = 1.50
    cfg.perclos_threshold = 0.35

    # Voice configuration
    cfg.voice_enabled = True

    if sys.platform == "win32":
        cfg.voice_command = (
            r"C:\Program Files\eSpeak NG\espeak-ng.exe"
        )

    cfg.voice_lang = "en"
    cfg.voice_rate = 150
    cfg.voice_volume = 180
    cfg.voice_cooldown = 10.0

    print("=" * 50)
    print(" LAPTOP DRIVER MONITORING SYSTEM")
    print(" Voice Alerts + Live Video")
    print("=" * 50)

    detector = FaceDetector(
        face_model,
        cfg.width,
        cfg.height,
        confidence=cfg.face_confidence,
        nms=cfg.face_nms,
        top_k=cfg.face_top_k,
        input_scale=cfg.face_input_scale
    )

    pose_estimator = HeadPoseEstimator(
        pose_model, threads=2
    )

    eye_estimator = EyeStateEstimator(
        eye_model, threads=2
    )

    eye_analyzer = EyeAnalyzer(cfg)
    state_machine = StateMachine(cfg)
    safety_assessor = SafetyAssessor(cfg)

    cap = None

    if not args.simulate_duration or not args.headless:

        cap = cv2.VideoCapture(
            args.camera_index,
            cv2.CAP_DSHOW
            if sys.platform == "win32"
            else cv2.CAP_ANY
        )

        cap.set(
            cv2.CAP_PROP_FRAME_WIDTH, cfg.width
        )

        cap.set(
            cv2.CAP_PROP_FRAME_HEIGHT, cfg.height
        )

        if not cap.isOpened():
            cap.release()
            cap = None

            if not args.simulate_duration:
                print("[ERROR] Cannot open webcam.")
                return

    voice = VoiceWarner(cfg)

    print(f"[VOICE] Active: {voice.active}")

    registered = send_dashboard_request(
        args.dashboard_url,
        "/api/session/start",
        {
            "session_id": args.vehicle_id,
            "driver_name": args.driver_name,
            "timestamp": timestamp(),
            "camera_backend": "laptop_webcam",
            "resolution": [cfg.width, cfg.height],
            "fps_target": 30.0
        }
    )

    print(
        "[DASHBOARD] "
        + ("Connected" if registered else "Offline")
    )

    video_sender = LiveVideoSender(
        args.dashboard_url if registered else "",
        args.vehicle_id,
        target_fps=12
    )

    last_status = 0.0
    last_log = time.monotonic()

    last_events = {}
    previous_state = "NORMAL"

    fps = 0.0
    fps_count = 0
    fps_timer = time.monotonic()
    start_time = time.monotonic()

    print("Starting camera. Press Q to quit.")

    try:
        voice.announce_setup_complete()

        while True:

            now = time.monotonic()

            if (
                args.simulate_duration
                and now - start_time > args.simulate_duration
            ):
                break

            if cap is not None:

                ret, frame = cap.read()

                if not ret or frame is None:
                    time.sleep(0.01)
                    continue

            else:
                frame = np.full(
                    (cfg.height, cfg.width, 3),
                    40, dtype=np.uint8
                )

                cv2.putText(
                    frame, "SIMULATION MODE",
                    (100, 240),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1, (255, 255, 255), 2
                )

                time.sleep(0.033)

            now = time.monotonic()
            now_ts = time.time()

            fps_count += 1

            if now - fps_timer >= 1.0:
                fps = fps_count / (now - fps_timer)
                fps_count = 0
                fps_timer = now

            face = None

            if cap is not None and not args.simulate_eyes_closed:
                faces = detector.detect(frame)

                if faces:
                    face = max(
                        faces, key=lambda f: f.area
                    )

            left_open = 0.85
            right_open = 0.85
            yaw = pitch = roll = 0.0

            simulated = (
                args.simulate_eyes_closed
                or cap is None
            )

            face_present = face is not None or simulated
            pose_valid = simulated

            if face is not None:

                pose = pose_estimator.estimate(
                    frame, face
                )

                if pose is not None:
                    yaw = pose.yaw
                    pitch = pose.pitch
                    roll = pose.roll
                    pose_valid = True

                obs = eye_estimator.estimate(
                    frame, face, yaw=yaw
                )

                if obs is not None:
                    left_open = obs.left_open
                    right_open = obs.right_open
                else:
                    obs = EyeObservation(
                        left_open=0.85,
                        right_open=0.85,
                        valid=False,
                        boxes=[]
                    )

            elif args.simulate_eyes_closed:

                left_open = right_open = 0.05

                obs = EyeObservation(
                    left_open=0.05,
                    right_open=0.05,
                    valid=True,
                    boxes=[]
                )

            else:

                obs = EyeObservation(
                    left_open=0.85,
                    right_open=0.85,
                    valid=simulated,
                    boxes=[]
                )

            eye_metrics = eye_analyzer.update(
                obs, now=now_ts
            )

            driver_state = state_machine.update(
                now=now_ts,
                yaw=yaw,
                pitch=pitch,
                roll=roll,
                eyes=eye_metrics,
                face_present=face_present,
                pose_valid=pose_valid
            )

            safety = safety_assessor.update(
                now_ts,
                driver=driver_state,
                face_present=face_present
            )

            # Voice warnings
            voice.update(
                now=time.monotonic(),
                safety=safety,
                driver_reason=driver_state.reason,
                driver_status=driver_state.status
            )

            perclos = eye_metrics.perclos
            closure = eye_metrics.closure_seconds

            if now - last_log >= 5:

                print(
                    f"[STATUS] FPS={fps:.1f} | "
                    f"State={driver_state.status} | "
                    f"Safety={safety.level}"
                )

                last_log = now

            # Draw AI detection box
            if face is not None:

                x, y, w, h = [
                    int(v) for v in face.box
                ]

                cv2.rectangle(
                    frame,
                    (x, y),
                    (x + w, y + h),
                    (0, 255, 0),
                    2
                )

            colors = {
                "GREEN": (0, 255, 0),
                "YELLOW": (0, 255, 255),
                "RED": (0, 0, 255)
            }

            color = colors.get(
                safety.level, (255, 255, 255)
            )

            cv2.rectangle(
                frame,
                (0, 0),
                (cfg.width, 95),
                (20, 20, 20),
                -1
            )

            cv2.putText(
                frame,
                f"SAFETY: {safety.level} | "
                f"STATE: {driver_state.status}",
                (12, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.60, color, 2
            )

            cv2.putText(
                frame,
                f"FPS: {fps:.1f} | "
                f"PERCLOS: {perclos:.2f} | "
                f"Closure: {closure:.1f}s",
                (12, 52),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (220, 220, 220), 1
            )

            cv2.putText(
                frame,
                f"Left: {left_open:.2f} | "
                f"Right: {right_open:.2f} | "
                "Q: Quit C: Calibrate",
                (12, 78),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50, (180, 180, 180), 1
            )

            # Send video without blocking the camera
            video_sender.submit(frame)

            # Dashboard status updates
            if now - last_status >= 1.0:

                send_dashboard_request(
                    args.dashboard_url,
                    "/api/status",
                    {
                        "session_id": args.vehicle_id,
                        "timestamp": timestamp(),
                        "driver_name": args.driver_name,
                        "safety_level": safety.level,
                        "safety_label": safety.label,
                        "safety_reason": safety.reason,
                        "state": driver_state.status,
                        "reason": driver_state.reason,
                        "message": safety.message,
                        "zone": driver_state.zone,
                        "identity_state": "OFF",
                        "perclos": round(float(perclos), 3),
                        "closure_seconds": round(
                            float(closure), 2
                        ),
                        "fps": round(float(fps), 1)
                    }
                )

                last_status = now

            # Save alert photographs and history
            alert_state = driver_state.status in (
                "DROWSY",
                "MICROSLEEP",
                "DISTRACTED",
                "CRITICAL",
                "NO_FACE"
            )

            event_key = (
                driver_state.status,
                safety.level,
                driver_state.reason
            )

            changed = event_key != previous_state

            cooldown = (
                now - last_events.get(
                    event_key, -100
                )
            ) >= 10

            if (
                alert_state
                and safety.level in ("YELLOW", "RED")
                and (changed or cooldown)
            ):

                sent = send_dashboard_request(
                    args.dashboard_url,
                    "/api/event",
                    {
                        "event_id": uuid.uuid4().hex,
                        "session_id": args.vehicle_id,
                        "timestamp": timestamp(),
                        "event": driver_state.status,
                        "kind": driver_state.status,
                        "severity": (
                            "CRITICAL"
                            if safety.level == "RED"
                            else "WARNING"
                        ),
                        "direction": driver_state.zone,
                        "message": (
                            f"{driver_state.status}: "
                            f"{driver_state.reason}"
                        ),
                        "safety_level": safety.level,
                        "safety_reason": safety.reason,
                        "driver_name": args.driver_name,
                        "perclos": round(float(perclos), 3),
                        "closure_seconds": round(
                            float(closure), 2
                        ),
                        "fps": round(float(fps), 1),
                        "snapshot_jpeg_base64":
                            encode_snapshot(frame)
                    }
                )

                print(
                    f"[EVENT {'SENT' if sent else 'FAILED'}] "
                    f"{driver_state.status}"
                )

                last_events[event_key] = now

            previous_state = event_key

            if not args.headless:

                cv2.imshow(
                    "Laptop Driver Monitoring Test",
                    frame
                )

                key = cv2.waitKey(1) & 0xFF

                if key in (ord("q"), ord("Q"), 27):
                    break

                if key in (ord("c"), ord("C")):
                    if pose_valid:
                        state_machine.calibrate(
                            yaw, pitch, roll
                        )
                        print("[CALIBRATE] Complete")

    finally:

        video_sender.shutdown()
        voice.shutdown()

        if cap is not None:
            cap.release()

        cv2.destroyAllWindows()

        send_dashboard_request(
            args.dashboard_url,
            "/api/session/end",
            {
                "session_id": args.vehicle_id,
                "timestamp": timestamp()
            }
        )

        print("Driver monitoring stopped.")


if __name__ == "__main__":
    main()
