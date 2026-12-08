"""
Light Theremin v3 — 3-Layer Wildlife Presence & Nature CV Pipeline ("Sonic Binoculars").

Layer 1 (Fast Ecology Thread · 25-30 fps · <2 ms):
  • Auto-exposure median shift subtraction (kills outdoor AE & cloud-step flicker)
  • 12x9 Farnebäck optical flow + Automatic Pan-Guard & handheld micro-stabilization
  • Dual-timescale adaptive background (fast 0.3s rustles + slow 12s frozen silhouettes)
  • Person & Vehicle ignore-masking from Layer 2 (walking friends never trigger sounds)
  • Wind vector + coherence, 3 ecological strata (sky/mid/ground), golden-hour color/warmth,
    foliage edge density, Canopy Harp 16-point scanline, and In-Box Micro-Motion.

Layer 2 (Async Wildlife ML Thread · 4-6 fps · Apple Silicon MPS):
  • Offline MegaDetector v6 (MDV6-yolov10-c / MDV6-yolov10-e): Animal / Person / Vehicle
  • Optional Stage-2 tiny crop species tagger (yolo11n.pt) ONLY when an animal is spotted.

Layer 3 (Creature Lifespan Tracker):
  • Persistent ID tracking (IoU + center proximity), 2-hit confirmation, smooth 0.8s birth swell,
    2.5s occlusion grace behind branches, spotlight selection, and In-Box Micro-Motion fusion.
"""
import math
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

from vision_input import FrameSource

HERE = Path(__file__).resolve().parent
MODELS_DIR = HERE / "models"

MD_FILES = {
    "c": "MDV6-yolov10-c.pt",
    "e": "MDV6-yolov10-e.pt",
}

COCO_LARGE_MAMMALS = {"elephant", "giraffe", "zebra", "bear", "horse", "cow", "sheep"}
COCO_MAMMALS = COCO_LARGE_MAMMALS | {"dog", "cat"}


def _iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / (area_a + area_b - inter)


# ---------------------------------------------- Layer 1: Fast Ecology Engine ---
class EcologyAnalyzer:
    """25-30 fps OpenCV ecological feature extractor (<2 ms/frame on Apple Silicon)."""

    W, H = 160, 120
    FW, FH = 80, 60

    def __init__(self):
        self.prev_gray = None
        self.prev_flow = None
        self.fast_bg = None
        self.slow_bg = None
        self.cam_state = "settled"  # "panning" | "settling" | "settled"
        self.settle_start = 0.0
        self.cam_speed = 0.0
        self.cam_vx = 0.0
        self.cam_vy = 0.0

        # Wind baseline calibration
        self.wind_floor = {"sky": 6.0, "mid": 7.0, "ground": 7.0}
        self.calibrating_until = 0.0
        self._calib_samples: dict[str, list[float]] = {"sky": [], "mid": [], "ground": []}

        # Slow color/light/texture smoothing
        self.warmth = 0.5
        self.saturation = 0.35
        self.luma = 0.5
        self.edge_density = 0.3
        self.rgb_swatch = [120, 130, 110]

        # Cached residual flow + fast_diff maps for In-Box Micro-Motion queries
        self._res_mag_80 = None
        self._fast_diff_160 = None
        self._slow_diff_160 = None
        self._canopy_prev = None

    def start_wind_calib(self, duration: float = 4.0):
        self.calibrating_until = time.monotonic() + duration
        self._calib_samples = {"sky": [], "mid": [], "ground": []}

    def reset_bg(self):
        self.fast_bg = None
        self.slow_bg = None

    def process(self, frame_bgr, ignore_boxes: list[tuple[float, float, float, float]],
                pan_thresh: float = 1.65, want_heatmap: bool = False) -> dict:
        now = time.monotonic()
        small = cv2.resize(frame_bgr, (self.W, self.H), interpolation=cv2.INTER_AREA)
        gray_u8 = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        gray = gray_u8.astype(np.float32)
        flow_u8 = cv2.resize(gray_u8, (self.FW, self.FH), interpolation=cv2.INTER_AREA)

        # Build person/vehicle ignore mask (1.0 = active nature, 0.0 = masked out)
        mask = np.ones((self.H, self.W), dtype=np.float32)
        mask_f = np.ones((self.FH, self.FW), dtype=np.float32)
        for (x1, y1, x2, y2) in ignore_boxes:
            pad_x = (x2 - x1) * 0.12
            pad_y = (y2 - y1) * 0.12
            ax1 = max(0, int((x1 - pad_x) * self.W))
            ay1 = max(0, int((y1 - pad_y) * self.H))
            ax2 = min(self.W, int((x2 + pad_x) * self.W))
            ay2 = min(self.H, int((y2 + pad_y) * self.H))
            mask[ay1:ay2, ax1:ax2] = 0.0
            mask_f[ay1 // 2:max(ay1 // 2 + 1, ay2 // 2), ax1 // 2:max(ax1 // 2 + 1, ax2 // 2)] = 0.0

        # Auto-exposure flicker killer: subtract frame-wide median luminance jump
        if self.prev_gray is not None:
            delta_luma = float(np.median(gray - self.prev_gray))
            if abs(delta_luma) > 0.4:
                gray_norm = np.clip(gray - delta_luma, 0.0, 255.0)
            else:
                gray_norm = gray
        else:
            gray_norm = gray

        # Optical flow & Automatic Pan-Guard
        grid_vecs = []
        wind_vx = wind_vy = wind_speed = coherence = 0.0
        if self.prev_flow is not None:
            flow = cv2.calcOpticalFlowFarneback(
                self.prev_flow, flow_u8, None,
                pyr_scale=0.5, levels=2, winsize=9, iterations=2, poly_n=5, poly_sigma=1.1, flags=0,
            )
            cam_vx = float(np.median(flow[..., 0]))
            cam_vy = float(np.median(flow[..., 1]))
            cam_spd = math.hypot(cam_vx, cam_vy)
            self.cam_vx = self.cam_vx * 0.5 + cam_vx * 0.5
            self.cam_vy = self.cam_vy * 0.5 + cam_vy * 0.5
            self.cam_speed = self.cam_speed * 0.55 + cam_spd * 0.45

            settle_thresh = pan_thresh * 0.55
            if self.cam_speed > pan_thresh:
                self.cam_state = "panning"
                self.settle_start = 0.0
            elif self.cam_state in ("panning", "settling"):
                if self.settle_start == 0.0:
                    self.settle_start = now
                    self.cam_state = "settling"
                elif now - self.settle_start >= 0.45:
                    self.cam_state = "settled"
                    self.fast_bg = gray_norm.copy()
                    self.slow_bg = gray_norm.copy()

            # Subtract global handheld jitter -> residual nature motion!
            res_fx = (flow[..., 0] - cam_vx) * mask_f
            res_fy = (flow[..., 1] - cam_vy) * mask_f
            res_mag = np.hypot(res_fx, res_fy)
            self._res_mag_80 = res_mag

            # Sample 12x9 flow vector grid for Control Center HUD + wind coherence
            gx_n, gy_n = 12, 9
            cw, ch = self.FW / gx_n, self.FH / gy_n
            sum_vx = sum_vy = sum_mag = 0.0
            valid_cells = 0
            for gy in range(gy_n):
                r0, r1 = int(gy * ch), int((gy + 1) * ch)
                for gx in range(gx_n):
                    c0, c1 = int(gx * cw), int((gx + 1) * cw)
                    vx = float(np.mean(res_fx[r0:r1, c0:c1]))
                    vy = float(np.mean(res_fy[r0:r1, c0:c1]))
                    m = math.hypot(vx, vy)
                    grid_vecs.append([round(vx, 2), round(vy, 2)])
                    if float(np.mean(mask_f[r0:r1, c0:c1])) > 0.5:
                        sum_vx += vx
                        sum_vy += vy
                        sum_mag += m
                        valid_cells += 1
            if valid_cells > 0:
                wind_vx = sum_vx / valid_cells
                wind_vy = sum_vy / valid_cells
                wind_speed = sum_mag / valid_cells
                coherence = min(1.0, math.hypot(wind_vx, wind_vy) / (wind_speed + 1e-4))
        else:
            grid_vecs = [[0.0, 0.0]] * (12 * 9)

        # Dual-timescale adaptive background subtraction
        if self.fast_bg is None or self.slow_bg is None:
            self.fast_bg = gray_norm.copy()
            self.slow_bg = gray_norm.copy()
        elif self.cam_state == "settled":
            self.fast_bg = 0.76 * self.fast_bg + 0.24 * gray_norm
            self.slow_bg = 0.992 * self.slow_bg + 0.008 * gray_norm
        else:
            # While panning/settling, track rapidly so no smear carries over
            self.fast_bg = 0.4 * self.fast_bg + 0.6 * gray_norm
            self.slow_bg = 0.5 * self.slow_bg + 0.5 * gray_norm

        fast_diff = np.abs(gray_norm - self.fast_bg) * mask
        slow_diff = np.abs(self.fast_bg - self.slow_bg) * mask
        self._fast_diff_160 = fast_diff
        self._slow_diff_160 = slow_diff

        # 3 Ecological strata: Sky (0..40), Mid (40..80), Ground (80..120)
        bands = {"sky": (0, 40), "mid": (40, 80), "ground": (80, 120)}
        calibrating = now < self.calibrating_until
        strata = {}
        for name, (r0, r1) in bands.items():
            fd = fast_diff[r0:r1, :]
            sd = slow_diff[r0:r1, :]
            raw_mean = float(np.mean(fd))
            if calibrating:
                self._calib_samples[name].append(raw_mean)
            elif self._calib_samples[name]:
                # Finalize 4s wind floor calibration!
                arr = np.array(self._calib_samples[name], dtype=np.float32)
                self.wind_floor[name] = float(np.mean(arr) + 1.5 * np.std(arr) + 2.5)
                self._calib_samples[name] = []

            floor = self.wind_floor[name]
            # Localized peak (95th percentile + max pos) is far better than plain average for spotting a bird/ripple!
            p95 = float(np.percentile(fd, 96))
            excess = max(0.0, (p95 - floor * 1.4) / 38.0)
            slow_p92 = float(np.percentile(sd, 92))
            slow_pres = max(0.0, min(1.0, (slow_p92 - 12.0) / 36.0))
            flat_idx = int(np.argmax(fd))
            py_local, px_local = divmod(flat_idx, self.W)
            strata[name] = {
                "energy": round(min(1.0, excess), 3),
                "slow": round(slow_pres, 3),
                "peak_x": round((px_local + 0.5) / self.W, 4),
                "peak_y": round((r0 + py_local + 0.5) / self.H, 4),
            }

        # Canopy Harp 16-point horizontal scanline (detects sky-gap crossings when pointing up!)
        scan_row = gray_u8[self.H // 2 - 2:self.H // 2 + 2, :].mean(axis=0)
        thresh_canopy = max(130.0, float(np.mean(gray_u8)) + 28.0)
        canopy_state = [float(scan_row[int((i + 0.5) * self.W / 16)]) >= thresh_canopy for i in range(16)]
        canopy_crossings = []
        if self._canopy_prev is not None:
            for i in range(16):
                if canopy_state[i] and not self._canopy_prev[i]:
                    canopy_crossings.append(i)
        self._canopy_prev = canopy_state

        # Slow ecological Color, Warmth, Cloud Luma & Foliage Edge Density (4s slew)
        mean_bgr = small.mean(axis=(0, 1))
        b_m, g_m, r_m = float(mean_bgr[0]), float(mean_bgr[1]), float(mean_bgr[2])
        warm_raw = max(0.0, min(1.0, ((r_m - b_m) / 110.0 + 1.0) * 0.5))
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        sat_raw = float(hsv[..., 1].mean()) / 255.0
        luma_raw = float(gray_u8.mean()) / 255.0
        sx = cv2.Sobel(gray_u8, cv2.CV_32F, 1, 0, ksize=3)
        sy = cv2.Sobel(gray_u8, cv2.CV_32F, 0, 1, ksize=3)
        edge_raw = min(1.0, float(np.hypot(sx, sy).mean()) / 65.0)

        a_col = 0.04
        self.warmth += (warm_raw - self.warmth) * a_col
        self.saturation += (sat_raw - self.saturation) * a_col
        self.luma += (luma_raw - self.luma) * a_col
        self.edge_density += (edge_raw - self.edge_density) * a_col
        self.rgb_swatch = [
            int(self.rgb_swatch[0] * 0.9 + r_m * 0.1),
            int(self.rgb_swatch[1] * 0.9 + g_m * 0.1),
            int(self.rgb_swatch[2] * 0.9 + b_m * 0.1),
        ]

        # Optional compact 32x24 Dual-Timescale heatmap for Control Center HUD
        heatmap = None
        if want_heatmap:
            hf = cv2.resize(fast_diff, (32, 24), interpolation=cv2.INTER_AREA)
            hs = cv2.resize(slow_diff, (32, 24), interpolation=cv2.INTER_AREA)
            heatmap = {
                "w": 32,
                "h": 24,
                "fast": np.clip(hf * 5.0, 0, 255).astype(np.uint8).flatten().tolist(),
                "slow": np.clip(hs * 4.0, 0, 255).astype(np.uint8).flatten().tolist(),
            }

        self.prev_gray = gray
        self.prev_flow = flow_u8

        return {
            "cam_state": "calibrating" if calibrating else self.cam_state,
            "cam_speed": round(self.cam_speed, 3),
            "pan_thresh": round(pan_thresh, 2),
            "strata": strata,
            "wind": {
                "vx": round(wind_vx, 3),
                "vy": round(wind_vy, 3),
                "speed": round(wind_speed, 3),
                "coherence": round(coherence, 3),
            },
            "flow_grid": grid_vecs,
            "color": {
                "warmth": round(self.warmth, 3),
                "sat": round(self.saturation, 3),
                "luma": round(self.luma, 3),
                "edge": round(self.edge_density, 3),
                "rgb": self.rgb_swatch,
            },
            "canopy_state": canopy_state,
            "canopy_crossings": canopy_crossings,
            "heatmap": heatmap,
        }

    def sample_box_motion(self, x1: float, y1: float, x2: float, y2: float) -> float:
        """Measure residual motion strictly inside a tracked creature's bounding box (ear flicks, steps!)."""
        if self.cam_state != "settled" or self._res_mag_80 is None or self._fast_diff_160 is None:
            return 0.0
        # Optical flow inside box (80x60)
        fx1 = max(0, min(self.FW - 1, int(x1 * self.FW)))
        fy1 = max(0, min(self.FH - 1, int(y1 * self.FH)))
        fx2 = max(fx1 + 1, min(self.FW, int(x2 * self.FW)))
        fy2 = max(fy1 + 1, min(self.FH, int(y2 * self.FH)))
        flow_m = float(np.percentile(self._res_mag_80[fy1:fy2, fx1:fx2], 85))

        # Fast pixel diff inside box (160x120)
        dx1 = max(0, min(self.W - 1, int(x1 * self.W)))
        dy1 = max(0, min(self.H - 1, int(y1 * self.H)))
        dx2 = max(dx1 + 1, min(self.W, int(x2 * self.W)))
        dy2 = max(dy1 + 1, min(self.H, int(y2 * self.H)))
        diff_m = float(np.percentile(self._fast_diff_160[dy1:dy2, dx1:dx2], 88))
        return round(min(1.0, flow_m / 2.2 * 0.6 + max(0.0, diff_m - 6.0) / 30.0 * 0.4), 3)


# ------------------------------------------- Layer 3: Creature Lifespan Tracker ---
class CreatureTracker:
    """
    Persistent multi-creature tracker with:
      • 2-hit confirmation (kills phantom bush/rock blips)
      • Smooth 0.8s birth presence swell
      • 2.5s occlusion grace when an animal steps behind an acacia branch
      • Person & Vehicle mask box cache
    """

    def __init__(self):
        self._next_id = 1
        self.creatures: dict[int, dict] = {}
        self.persons: list[dict] = []
        self.vehicles: list[dict] = []
        self._last_mask_t = 0.0

    def reset(self):
        self.creatures.clear()
        self.persons.clear()
        self.vehicles.clear()

    def ignore_boxes(self, now: float | None = None) -> list[tuple[float, float, float, float]]:
        now = now or time.monotonic()
        if now - self._last_mask_t > 1.0:
            return []
        return [(b["x1"], b["y1"], b["x2"], b["y2"]) for b in (self.persons + self.vehicles)]

    def update(self, animals: list[dict], persons: list[dict], vehicles: list[dict],
               ecology: EcologyAnalyzer | None = None):
        now = time.monotonic()
        self.persons = persons
        self.vehicles = vehicles
        self._last_mask_t = now

        matched_ids = set()
        used_dets = set()

        # Greedy best-IoU + proximity matching
        pairs = []
        for cid, tr in self.creatures.items():
            tb = (tr["x1"], tr["y1"], tr["x2"], tr["y2"])
            for di, d in enumerate(animals):
                db = (d["x1"], d["y1"], d["x2"], d["y2"])
                iou = _iou(tb, db)
                dist = math.hypot(tr["cx"] - d["cx"], tr["cy"] - d["cy"])
                score = iou * 2.0 + max(0.0, 0.35 - dist)
                if iou > 0.12 or dist < 0.18:
                    pairs.append((score, cid, di))
        pairs.sort(reverse=True)

        for _, cid, di in pairs:
            if cid in matched_ids or di in used_dets:
                continue
            matched_ids.add(cid)
            used_dets.add(di)
            tr = self.creatures[cid]
            d = animals[di]
            dt = max(0.05, now - tr["last_seen"])
            old_cx, old_cy = tr["cx"], tr["cy"]
            # Smooth box coordinates gently so HUD & chords feel liquid
            a = 0.55
            for k in ("x1", "y1", "x2", "y2", "cx", "cy", "area"):
                tr[k] = tr[k] * (1.0 - a) + d[k] * a
            tr["vx"] = (tr["cx"] - old_cx) / dt
            tr["vy"] = (tr["cy"] - old_cy) / dt
            tr["conf"] = tr["conf"] * 0.4 + d["conf"] * 0.6
            tr["hits"] += 1
            tr["last_seen"] = now
            # Upgrade archetype/species if Stage-2 tagger identified something specific
            if d.get("species") and d["species"] != "wildlife":
                tr["species"] = d["species"]
                tr["kind"] = d["kind"]
            elif tr["species"] == "wildlife":
                tr["kind"] = self._infer_kind(tr)
            if tr["hits"] >= 2:
                tr["state"] = "active"
                tr["presence"] = min(1.0, tr["presence"] + dt / 0.75)

        # Spawn nascent tracks for unmatched detections
        for di, d in enumerate(animals):
            if di in used_dets:
                continue
            cid = self._next_id
            self._next_id += 1
            entry = {
                "id": cid,
                "x1": d["x1"], "y1": d["y1"], "x2": d["x2"], "y2": d["y2"],
                "cx": d["cx"], "cy": d["cy"], "area": d["area"],
                "vx": 0.0, "vy": 0.0,
                "conf": d["conf"],
                "species": d.get("species", "wildlife"),
                "kind": d.get("kind") or self._infer_kind(d),
                "hits": 1,
                "state": "nascent",
                "presence": 0.15,
                "micro_motion": 0.0,
                "born_at": now,
                "last_seen": now,
            }
            self.creatures[cid] = entry

        # Age unmatched tracks (2.5s occlusion grace for confirmed animals!)
        retire = []
        for cid, tr in self.creatures.items():
            if cid in matched_ids:
                continue
            miss_age = now - tr["last_seen"]
            if tr["hits"] < 2:
                if miss_age > 0.6:
                    retire.append(cid)
            else:
                if miss_age <= 2.5:
                    tr["state"] = "occluded"
                    tr["presence"] = max(0.25, tr["presence"] - 0.06)
                elif miss_age <= 3.6:
                    tr["state"] = "departing"
                    tr["presence"] = max(0.0, tr["presence"] - 0.18)
                    if tr["presence"] <= 0.01:
                        retire.append(cid)
                else:
                    retire.append(cid)
        for cid in retire:
            del self.creatures[cid]

        # Sample In-Box Micro-Motion from Layer 1
        if ecology is not None:
            for tr in self.creatures.values():
                if tr["state"] == "active":
                    mm = ecology.sample_box_motion(tr["x1"], tr["y1"], tr["x2"], tr["y2"])
                    tr["micro_motion"] = round(tr["micro_motion"] * 0.45 + mm * 0.55, 3)
                else:
                    tr["micro_motion"] = round(tr["micro_motion"] * 0.7, 3)

    @staticmethod
    def _infer_kind(d: dict) -> str:
        area = d.get("area", 0.02)
        cy = d.get("cy", 0.5)
        spd = math.hypot(d.get("vx", 0.0), d.get("vy", 0.0))
        if (cy < 0.36 and area < 0.025) or (area < 0.012 and spd > 0.18):
            return "bird"
        if area > 0.085:
            return "large_mammal"
        return "mammal"

    def refresh_micro_motion(self, ecology: EcologyAnalyzer):
        """Called at 30 fps from Layer 1 so ear flicks & tail swings react instantaneously!"""
        for tr in self.creatures.values():
            if tr["state"] == "active":
                mm = ecology.sample_box_motion(tr["x1"], tr["y1"], tr["x2"], tr["y2"])
                tr["micro_motion"] = round(tr["micro_motion"] * 0.5 + mm * 0.5, 3)

    def summary(self) -> dict:
        confirmed = [
            {
                "id": tr["id"],
                "kind": tr["kind"],
                "species": tr["species"],
                "state": tr["state"],
                "conf": round(tr["conf"], 2),
                "presence": round(tr["presence"], 3),
                "x1": round(tr["x1"], 4), "y1": round(tr["y1"], 4),
                "x2": round(tr["x2"], 4), "y2": round(tr["y2"], 4),
                "cx": round(tr["cx"], 4), "cy": round(tr["cy"], 4),
                "area": round(tr["area"], 4),
                "vx": round(tr["vx"], 3), "vy": round(tr["vy"], 3),
                "micro_motion": tr["micro_motion"],
            }
            for tr in self.creatures.values()
            if tr["hits"] >= 2
        ]
        mammals = [c for c in confirmed if c["kind"] != "bird"]
        birds = [c for c in confirmed if c["kind"] == "bird"]
        spotlight = None
        if mammals:
            # Prefer creature closest to center reticle weighted by proximity & presence
            spotlight = max(
                mammals,
                key=lambda c: (1.25 - math.hypot(c["cx"] - 0.5, c["cy"] - 0.5)) * (0.4 + math.sqrt(c["area"])) * c["presence"],
            )
        return {
            "creatures": confirmed,
            "spotlight": spotlight,
            "mammals": mammals,
            "birds": birds,
            "herd_count": len(mammals),
            "persons": [
                {"x1": round(b["x1"], 4), "y1": round(b["y1"], 4), "x2": round(b["x2"], 4), "y2": round(b["y2"], 4), "conf": round(b["conf"], 2)}
                for b in self.persons
            ],
            "vehicles": [
                {"x1": round(b["x1"], 4), "y1": round(b["y1"], 4), "x2": round(b["x2"], 4), "y2": round(b["y2"], 4), "conf": round(b["conf"], 2)}
                for b in self.vehicles
            ],
        }


# ----------------------------------------- Layer 2: Async MegaDetector Worker ---
class WildlifeDetector:
    """Runs offline MegaDetector v6 (+ optional tiny yolo11n crop tagger) on Apple Silicon MPS."""

    def __init__(self, variant: str = "c", use_species: bool = True):
        self.variant = variant if variant in MD_FILES else "c"
        self.use_species = use_species
        self.model = None
        self.species_model = None
        self.device = "cpu"
        self.status = "unloaded"  # "unloaded" | "loading" | "ready" | "missing_weights" | "error"
        self.model_name = MD_FILES[self.variant]
        self.infer_ms = 0.0
        self.ml_fps = 0.0
        self._last_infer_t = 0.0
        self._lock = threading.Lock()

    def available_variants(self) -> list[str]:
        return [k for k, fname in MD_FILES.items() if (MODELS_DIR / fname).exists()]

    def load(self, variant: str | None = None) -> bool:
        if variant and variant in MD_FILES:
            self.variant = variant
        fname = MD_FILES[self.variant]
        path = MODELS_DIR / fname
        with self._lock:
            self.model_name = fname
            if not path.exists():
                self.model = None
                self.status = "missing_weights"
                return False
            self.status = "loading"
        try:
            import torch
            from ultralytics import YOLO

            dev = "mps" if torch.backends.mps.is_available() else "cpu"
            m = YOLO(str(path))
            sp_path = MODELS_DIR / "yolo11n.pt"
            sp = YOLO(str(sp_path)) if (self.use_species and sp_path.exists()) else None
            # Warmup once on a tiny dummy tensor so first real frame is snappy
            if CV2_OK:
                m.predict(np.zeros((320, 480, 3), dtype=np.uint8), imgsz=480, device=dev, verbose=False)
            with self._lock:
                self.model = m
                self.species_model = sp
                self.device = dev
                self.status = "ready"
            print(f"Wildlife ML ready: {fname} on {dev.upper()}" + (" + yolo11n crop tagger" if sp else ""))
            return True
        except Exception as e:
            print(f"!! Wildlife ML load error: {e}")
            with self._lock:
                self.model = None
                self.status = "error"
            return False

    def detect(self, frame_bgr, conf: float = 0.35) -> tuple[list[dict], list[dict], list[dict]]:
        with self._lock:
            m = self.model
            sp = self.species_model
            dev = self.device
        if m is None or frame_bgr is None:
            return [], [], []
        h, w = frame_bgr.shape[:2]
        t0 = time.monotonic()
        res = m.predict(frame_bgr, imgsz=480, conf=conf, device=dev, verbose=False)
        elapsed_ms = (time.monotonic() - t0) * 1000.0
        now = time.monotonic()
        with self._lock:
            self.infer_ms = self.infer_ms * 0.7 + elapsed_ms * 0.3 if self.infer_ms else elapsed_ms
            if self._last_infer_t > 0:
                dt = max(1e-3, now - self._last_infer_t)
                self.ml_fps = self.ml_fps * 0.7 + (1.0 / dt) * 0.3
            self._last_infer_t = now

        animals, persons, vehicles = [], [], []
        if not res:
            return animals, persons, vehicles
        boxes = res[0].boxes
        if boxes is None or len(boxes) == 0:
            return animals, persons, vehicles

        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        clss = boxes.cls.cpu().numpy().astype(int)
        names = getattr(m, "names", {0: "animal", 1: "person", 2: "vehicle"})

        for box, cf, cl in zip(xyxy, confs, clss):
            x1 = max(0.0, min(1.0, float(box[0]) / w))
            y1 = max(0.0, min(1.0, float(box[1]) / h))
            x2 = max(0.0, min(1.0, float(box[2]) / w))
            y2 = max(0.0, min(1.0, float(box[3]) / h))
            if x2 <= x1 or y2 <= y1:
                continue
            item = {
                "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                "cx": (x1 + x2) * 0.5, "cy": (y1 + y2) * 0.5,
                "area": (x2 - x1) * (y2 - y1),
                "conf": float(cf),
                "species": "wildlife",
                "kind": "",
            }
            cname = str(names.get(int(cl), "")).lower()
            if cname == "person" or int(cl) == 1:
                persons.append(item)
            elif cname == "vehicle" or int(cl) == 2:
                vehicles.append(item)
            else:
                # Stage-2 optional crop tagging for bird vs giraffe/zebra/elephant
                if sp is not None and item["area"] >= 0.004:
                    self._tag_species(frame_bgr, item, sp, dev)
                animals.append(item)
        return animals, persons, vehicles

    @staticmethod
    def _tag_species(frame_bgr, item: dict, sp, dev: str):
        h, w = frame_bgr.shape[:2]
        pad_x = (item["x2"] - item["x1"]) * 0.15
        pad_y = (item["y2"] - item["y1"]) * 0.15
        cx1 = max(0, int((item["x1"] - pad_x) * w))
        cy1 = max(0, int((item["y1"] - pad_y) * h))
        cx2 = min(w, int((item["x2"] + pad_x) * w))
        cy2 = min(h, int((item["y2"] + pad_y) * h))
        if cx2 - cx1 < 24 or cy2 - cy1 < 24:
            return
        crop = frame_bgr[cy1:cy2, cx1:cx2]
        try:
            r = sp.predict(crop, imgsz=256, conf=0.32, device=dev, verbose=False)
            if not r or r[0].boxes is None or len(r[0].boxes) == 0:
                return
            names = getattr(sp, "names", {})
            best_i = int(r[0].boxes.conf.argmax())
            lbl = str(names.get(int(r[0].boxes.cls[best_i]), "")).lower()
            if lbl == "bird":
                item["species"] = "bird"
                item["kind"] = "bird"
            elif lbl in COCO_LARGE_MAMMALS:
                item["species"] = lbl
                item["kind"] = "large_mammal"
            elif lbl in COCO_MAMMALS:
                item["species"] = lbl
                item["kind"] = "mammal"
        except Exception:
            pass

    def telemetry(self) -> dict:
        with self._lock:
            return {
                "status": self.status,
                "variant": self.variant,
                "model": self.model_name,
                "device": self.device.upper(),
                "infer_ms": round(self.infer_ms, 1),
                "ml_fps": round(self.ml_fps, 1),
                "available": self.available_variants(),
            }


# ------------------------------------ High-Level Async Nature Vision Pipeline ---
class NatureVisionPipeline:
    """
    Coordinates FrameSource + Layer 1 Ecology (25-30 fps) + Layer 2 MegaDetector (4-6 fps)
    + Layer 3 CreatureTracker + zero-overhead on-demand MJPEG viewfinder encoding.
    """

    def __init__(self, source: str = "auto", md_variant: str = "c", on_update=None):
        self.source = FrameSource(source)
        self.ecology = EcologyAnalyzer()
        self.detector = WildlifeDetector(variant=md_variant)
        self.tracker = CreatureTracker()
        self.on_update = on_update  # callback(vision_snapshot, raw_frame_bgr)

        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._eco_thread: threading.Thread | None = None
        self._ml_thread: threading.Thread | None = None
        self._running = False

        # Dynamic config pushed from settings
        self.pan_thresh = 1.65
        self.ml_conf = 0.35
        self.ml_enabled = True
        self.want_heatmap = False
        self.mjpeg_watchers = 0

        # Latest snapshots
        self._latest_eco: dict = {}
        self._latest_creatures: dict = self.tracker.summary()
        self._latest_jpeg: bytes = b""
        self._latest_jpeg_seq: int = 0
        self._eco_fps = 0.0

    @property
    def running(self) -> bool:
        return self._running

    def start(self, source: str | None = None, md_variant: str | None = None):
        if self._running:
            if source and source != self.source.source:
                self.switch_source(source)
            if md_variant and md_variant != self.detector.variant:
                self.switch_model(md_variant)
            return
        self._stop.clear()
        self._running = True
        self.source.start(source)
        if md_variant:
            self.detector.variant = md_variant
        self._eco_thread = threading.Thread(target=self._run_ecology, name="NatureEco", daemon=True)
        self._ml_thread = threading.Thread(target=self._run_ml, name="NatureML", daemon=True)
        self._eco_thread.start()
        self._ml_thread.start()

    def stop(self):
        self._running = False
        self._stop.set()
        self.source.stop()
        for t in (self._eco_thread, self._ml_thread):
            if t and t.is_alive():
                t.join(timeout=2.0)
        self._eco_thread = None
        self._ml_thread = None

    def switch_source(self, source: str):
        self.ecology.reset_bg()
        self.tracker.reset()
        self.source.start(source)

    def switch_model(self, variant: str):
        if variant in MD_FILES:
            threading.Thread(target=self.detector.load, args=(variant,), daemon=True).start()

    def learn_wind(self):
        self.ecology.start_wind_calib(4.0)

    def push_phone_jpeg(self, data: bytes):
        self.source.push_jpeg(data)

    def latest_jpeg(self) -> tuple[bytes, int]:
        with self._lock:
            return self._latest_jpeg, self._latest_jpeg_seq

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "running": self._running,
                "cv2_ok": CV2_OK,
                "cam": self.source.info(),
                "eco_fps": round(self._eco_fps, 1),
                "ml": self.detector.telemetry(),
                "eco": self._latest_eco,
                "wildlife": self._latest_creatures,
            }

    def _run_ecology(self):
        last_seq = 0
        last_t = time.monotonic()
        last_jpeg_t = 0.0
        while not self._stop.is_set():
            frame, ts, seq = self.source.latest()
            if frame is None or seq == last_seq:
                self._stop.wait(0.012)
                continue
            last_seq = seq
            now = time.monotonic()
            dt = max(1e-3, now - last_t)
            last_t = now
            self._eco_fps = self._eco_fps * 0.85 + min(60.0, 1.0 / dt) * 0.15

            with self._lock:
                ign = self.tracker.ignore_boxes(now)
            eco = self.ecology.process(frame, ign, pan_thresh=self.pan_thresh, want_heatmap=self.want_heatmap)
            with self._lock:
                self.tracker.refresh_micro_motion(self.ecology)
                wl = self.tracker.summary()
                self._latest_eco = eco
                self._latest_creatures = wl

            # Zero-cost headless mode: ONLY encode MJPEG while a browser tab is watching /video!
            if self.mjpeg_watchers > 0 and (now - last_jpeg_t >= 0.062) and CV2_OK:
                last_jpeg_t = now
                ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 72])
                if ok:
                    with self._lock:
                        self._latest_jpeg = buf.tobytes()
                        self._latest_jpeg_seq += 1

            if self.on_update:
                try:
                    self.on_update(self.snapshot(), frame)
                except Exception as e:
                    print(f"!! nature callback error: {e}")

    def _run_ml(self):
        # Load cached MegaDetector weights on the background ML thread (never blocks startup!)
        self.detector.load()
        last_seq = 0
        while not self._stop.is_set():
            if not self.ml_enabled or self.detector.status != "ready":
                self._stop.wait(0.25)
                continue
            frame, ts, seq = self.source.latest()
            if frame is None or seq == last_seq:
                self._stop.wait(0.05)
                continue
            last_seq = seq
            t0 = time.monotonic()
            animals, persons, vehicles = self.detector.detect(frame, conf=self.ml_conf)
            with self._lock:
                self.tracker.update(animals, persons, vehicles, ecology=self.ecology)
                self._latest_creatures = self.tracker.summary()
            # Target ~5.5 fps (~180 ms loop) so M2 Air stays cool in a closed backpack!
            spent = time.monotonic() - t0
            if spent < 0.175:
                self._stop.wait(0.175 - spent)
