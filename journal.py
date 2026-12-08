"""
Light Theremin v3 — Optional Field Journal (MIDI Soundtrack + Wildlife Sighting Snapshots).
Writes cleanly into ./journals/walk_YYYYMMDD_HHMM/ when enabled.
"""
import datetime
import json
import threading
import time
from pathlib import Path

try:
    import cv2
    CV2_OK = True
except ImportError:
    cv2 = None
    CV2_OK = False

HERE = Path(__file__).resolve().parent
JOURNALS_DIR = HERE / "journals"


class FieldJournal:
    """Records live MIDI events to a standard .mid file and saves high-confidence wildlife snapshots."""

    def __init__(self):
        self._lock = threading.Lock()
        self.active = False
        self.dir: Path | None = None
        self.events: list[tuple[float, str, dict]] = []
        self.sightings: list[dict] = []
        self.last_snap_by_id: dict[int, float] = {}
        self.started_at = 0.0
        self.snap_count = 0

    def start(self) -> str:
        with self._lock:
            if self.active and self.dir:
                return str(self.dir)
            stamp = datetime.datetime.now().strftime("walk_%Y%m%d_%H%M%S")
            self.dir = JOURNALS_DIR / stamp
            self.dir.mkdir(parents=True, exist_ok=True)
            self.events = []
            self.sightings = []
            self.last_snap_by_id = {}
            self.started_at = time.monotonic()
            self.snap_count = 0
            self.active = True
            return str(self.dir)

    def record_midi(self, kind: str, kw: dict):
        if not self.active or kind == "clock":
            return
        with self._lock:
            if self.active:
                self.events.append((time.monotonic() - self.started_at, kind, dict(kw)))

    def maybe_snapshot(self, frame_bgr, creature: dict, chord_label: str, progression: str):
        """Save a clean annotated snapshot when a confirmed creature crosses high confidence."""
        if not self.active or not CV2_OK or frame_bgr is None or not self.dir:
            return
        cid = int(creature.get("id", 0))
        conf = float(creature.get("conf", 0.0))
        if conf < 0.68 or creature.get("state") != "active":
            return
        now = time.monotonic()
        with self._lock:
            if not self.active:
                return
            if now - self.last_snap_by_id.get(cid, 0.0) < 15.0:
                return
            self.last_snap_by_id[cid] = now
            self.snap_count += 1
            idx = self.snap_count
            out_dir = self.dir

        # Draw a crisp subtle corner label on a copy outside the hot lock
        img = frame_bgr.copy()
        h, w = img.shape[:2]
        x1 = int(creature["x1"] * w)
        y1 = int(creature["y1"] * h)
        x2 = int(creature["x2"] * w)
        y2 = int(creature["y2"] * h)
        col = (248, 189, 56) if creature.get("kind") == "bird" else (63, 210, 255)
        cv2.rectangle(img, (x1, y1), (x2, y2), col, 2)
        tag = f"{creature.get('species', creature.get('kind', 'wildlife')).upper()} {int(conf * 100)}% | {chord_label}"
        cv2.putText(img, tag, (max(8, x1), max(22, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2, cv2.LINE_AA)

        fname = f"sighting_{idx:03d}.jpg"
        try:
            cv2.imwrite(str(out_dir / fname), img, [int(cv2.IMWRITE_JPEG_QUALITY), 86])
            entry = {
                "file": fname,
                "t": round(now - self.started_at, 2),
                "iso": datetime.datetime.now().isoformat(timespec="seconds"),
                "creature_id": cid,
                "kind": creature.get("kind"),
                "species": creature.get("species"),
                "conf": round(conf, 3),
                "chord": chord_label,
                "progression": progression,
            }
            with self._lock:
                self.sightings.append(entry)
                (out_dir / "sightings.json").write_text(json.dumps(self.sightings, indent=2) + "\n")
        except Exception as e:
            print(f"!! journal snapshot error: {e}")

    def stop(self) -> dict:
        with self._lock:
            if not self.active:
                return {"saved": False}
            self.active = False
            out_dir = self.dir
            events = list(self.events)
            snaps = self.snap_count
            self.events.clear()

        saved_mid = ""
        if out_dir and events:
            try:
                import mido
                mid = mido.MidiFile(ticks_per_beat=480)
                track = mido.MidiTrack()
                mid.tracks.append(track)
                # 120 BPM standard MIDI timebase (1 beat = 0.5 s => 960 ticks/sec)
                track.append(mido.MetaMessage("set_tempo", tempo=500000, time=0))
                last_tick = 0
                for t_s, kind, kw in events:
                    cur_tick = max(last_tick, int(round(t_s * 960.0)))
                    dt_ticks = cur_tick - last_tick
                    last_tick = cur_tick
                    try:
                        track.append(mido.Message(kind, time=dt_ticks, **kw))
                    except Exception:
                        pass
                mid_path = out_dir / "soundtrack.mid"
                mid.save(str(mid_path))
                saved_mid = str(mid_path)
            except Exception as e:
                print(f"!! journal MIDI save error: {e}")
        return {"saved": True, "dir": str(out_dir) if out_dir else "", "midi": saved_mid, "sightings": snaps}

    def status(self) -> dict:
        with self._lock:
            return {
                "active": self.active,
                "events": len(self.events),
                "sightings": self.snap_count,
                "dir": self.dir.name if self.dir else "",
            }
