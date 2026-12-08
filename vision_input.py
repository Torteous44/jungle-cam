"""
Light Theremin v3 — Resilient Camera Input Layer for Nature / Wildlife CV.
Supports:
  1. Apple Continuity Camera / macOS AVFoundation webcams (zero Wi-Fi / zero signal!)
  2. iPhone Safari Hotspot JPEG stream (live viewfinder fallback)
  3. Local video file replay (--video safari.mp4 for tuning & testing at home)
"""
import json
import platform
import subprocess
import threading
import time
from pathlib import Path

try:
    import cv2
    import numpy as np
    CV2_OK = True
except ImportError:
    cv2 = None
    np = None
    CV2_OK = False


def _macos_camera_names() -> list[str]:
    """Query macOS camera display names (FaceTime HD, iPhone Continuity Camera, etc.)."""
    if platform.system() != "Darwin":
        return []
    try:
        out = subprocess.check_output(
            ["system_profiler", "SPCameraDataType", "-json"],
            stderr=subprocess.DEVNULL,
            timeout=2.5,
            text=True,
        )
        data = json.loads(out)
        cams = data.get("SPCameraDataType", [])
        return [c.get("_name", "") for c in cams if isinstance(c, dict) and c.get("_name")]
    except Exception:
        return []


def list_cameras(max_idx: int = 4) -> list[dict]:
    """Probe available local cameras via AVFoundation (macOS) or default backend."""
    if not CV2_OK:
        return []
    backend = cv2.CAP_AVFOUNDATION if platform.system() == "Darwin" else cv2.CAP_ANY
    sys_names = _macos_camera_names()
    found = []
    for idx in range(max_idx):
        cap = cv2.VideoCapture(idx, backend)
        if not cap.isOpened():
            cap.release()
            continue
        ok, frame = cap.read()
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or (frame.shape[1] if ok and frame is not None else 0))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or (frame.shape[0] if ok and frame is not None else 0))
        cap.release()
        if not ok or frame is None:
            continue
        hint = sys_names[idx] if idx < len(sys_names) else ""
        label = f"Camera {idx}" + (f" · {hint}" if hint else "") + f" ({w}×{h})"
        found.append({"id": f"cam:{idx}", "index": idx, "label": label, "name": hint, "w": w, "h": h})
    return found


def pick_best_camera(cameras: list[dict] | None = None) -> int:
    """
    Prefer an iPhone Continuity Camera or external USB camera over the built-in FaceTime cam.
    Falls back to index 0 if only one camera is connected.
    """
    cams = cameras if cameras is not None else list_cameras()
    if not cams:
        return 0
    for c in cams:
        nm = (c.get("name") or "").lower()
        if "iphone" in nm or "continuity" in nm or "desk view" in nm:
            return c["index"]
    # On macOS, Continuity Camera often appears at index 0 or 1; if >1 camera exists, prefer non-FaceTime
    for c in cams:
        nm = (c.get("name") or "").lower()
        if nm and "facetime" not in nm and "built-in" not in nm:
            return c["index"]
    return cams[0]["index"]


class FrameSource:
    """
    Thread-safe live frame hub supporting Continuity Camera / webcam,
    iPhone Hotspot JPEG stream, and local video replay with auto-reconnect.
    """

    def __init__(self, source: str = "auto"):
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._source = source  # "auto" | "cam:0" | "cam:1" | "phone" | "video:/path"
        self._frame = None
        self._ts = 0.0
        self._seq = 0
        self._fps = 0.0
        self._status = "idle"  # "idle" | "connecting" | "live" | "reconnecting" | "no_cv2"
        self._label = source
        self._phone_last_ts = 0.0

    @property
    def source(self) -> str:
        return self._source

    def info(self) -> dict:
        with self._lock:
            age = (time.monotonic() - self._ts) if self._ts else 999.0
            return {
                "source": self._source,
                "label": self._label,
                "status": self._status if age < 1.5 or self._status != "live" else "reconnecting",
                "fps": round(self._fps, 1),
                "has_frame": self._frame is not None and age < 2.0,
            }

    def latest(self):
        """Return (frame_bgr, ts, seq) or (None, 0.0, 0)."""
        with self._lock:
            return self._frame, self._ts, self._seq

    def push_jpeg(self, data: bytes):
        """Accept a JPEG frame streamed from the iPhone Safari Nature Viewfinder."""
        if not CV2_OK or not data:
            return
        arr = np.frombuffer(data, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            return
        now = time.monotonic()
        with self._lock:
            if self._phone_last_ts > 0:
                dt = max(1e-3, now - self._phone_last_ts)
                self._fps = self._fps * 0.8 + min(60.0, 1.0 / dt) * 0.2
            self._phone_last_ts = now
            self._frame = img
            self._ts = now
            self._seq += 1
            self._status = "live"
            self._label = "iPhone Hotspot Stream"

    def start(self, source: str | None = None):
        if source is not None:
            self._source = source
        self.stop()
        if not CV2_OK:
            with self._lock:
                self._status = "no_cv2"
                self._label = "OpenCV not installed"
            return
        if self._source == "phone":
            with self._lock:
                self._status = "connecting"
                self._label = "Waiting for iPhone stream…"
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run_capture, name="FrameSource", daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._thread = None

    def _open_cap(self):
        src = self._source
        if src.startswith("video:"):
            path = src[6:]
            if not Path(path).exists():
                with self._lock:
                    self._status = "error"
                    self._label = f"Missing video: {Path(path).name}"
                return None, True, 25.0
            cap = cv2.VideoCapture(path)
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
            if fps < 5 or fps > 120:
                fps = 25.0
            with self._lock:
                self._label = f"Replay: {Path(path).name}"
            return cap, True, fps

        backend = cv2.CAP_AVFOUNDATION if platform.system() == "Darwin" else cv2.CAP_ANY
        if src == "auto" or src == "continuity":
            idx = pick_best_camera()
        elif src.startswith("cam:"):
            idx = int(src[4:])
        elif src.isdigit():
            idx = int(src)
        else:
            idx = 0

        cap = cv2.VideoCapture(idx, backend)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_FPS, 30)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            with self._lock:
                self._label = f"Camera {idx}"
        return cap, False, 30.0

    def _run_capture(self):
        while not self._stop.is_set():
            with self._lock:
                self._status = "connecting"
            cap, is_video, vid_fps = self._open_cap()
            if cap is None or not cap.isOpened():
                if cap is not None:
                    cap.release()
                with self._lock:
                    self._status = "reconnecting"
                self._stop.wait(1.2)
                continue

            fails = 0
            last_t = time.monotonic()
            frame_period = 1.0 / max(5.0, vid_fps)
            try:
                while not self._stop.is_set():
                    t0 = time.monotonic()
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        if is_video:
                            # Seamlessly loop test wildlife videos
                            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                            continue
                        fails += 1
                        if fails >= 15:
                            with self._lock:
                                self._status = "reconnecting"
                            break
                        time.sleep(0.03)
                        continue

                    fails = 0
                    # Normalize unusually large camera frames down to 640px wide for speed & battery
                    h, w = frame.shape[:2]
                    if w > 720:
                        scale = 640.0 / w
                        frame = cv2.resize(frame, (640, max(240, int(round(h * scale)))), interpolation=cv2.INTER_AREA)

                    now = time.monotonic()
                    dt = max(1e-3, now - last_t)
                    last_t = now
                    with self._lock:
                        # Yield to incoming phone stream if active in "auto" mode
                        if self._source == "auto" and (now - self._phone_last_ts < 1.5):
                            continue
                        self._fps = self._fps * 0.85 + min(60.0, 1.0 / dt) * 0.15
                        self._frame = frame
                        self._ts = now
                        self._seq += 1
                        self._status = "live"

                    if is_video:
                        spent = time.monotonic() - t0
                        if spent < frame_period:
                            self._stop.wait(frame_period - spent)
                    else:
                        # Cap camera polling gently near 30 fps so M2 Air stays cool in a backpack
                        spent = time.monotonic() - t0
                        if spent < 0.031:
                            self._stop.wait(0.031 - spent)
            finally:
                cap.release()
            if not self._stop.is_set():
                self._stop.wait(1.0)
