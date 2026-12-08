"""
Light Theremin v3 — JIANT FM Music Engine, One-Euro Physics, Gesture Detector,
8-Voice Global Multi-Track Allocator, JIANT CC/AT Mod Matrix, and Precision Clock.
"""
import copy
import heapq
import math
import random
import sys
import time
from collections import deque

from music import (
    NAMES,
    PROGRESSIONS,
    SCALES,
    VOICINGS,
    MelodicBrain,
    build_chord,
    build_harp_strings,
    clamp,
    deg_note,
    euclidean_pattern,
    note_name,
    scale_shimmer_note,
    snap_to_scale,
    zone_label,
)

FM1_HINTS = ("fm-1", "fm1", "m-vave", "mvave", "m vave", "jiant", "felucca")

SUBDIV_BEATS = {
    "1/4": 1.0,
    "1/8": 0.5,
    "1/8d": 0.75,
    "1/16": 0.25,
    "1/8t": 1.0 / 3.0,
    "3/16": 0.75,
}

# JIANT FM native MIDI CC catalog (used by UI dropdowns and validation)
JIANT_DESTS = [
    ("cc:102", "Post-Filter Cutoff (CC 102)"),
    ("cc:74", "Engine Cutoff (CC 74)"),
    ("cc:103", "Post-Filter Res (CC 103)"),
    ("cc:71", "Engine Resonance (CC 71)"),
    ("cc:104", "Drive (CC 104)"),
    ("cc:91", "Reverb Send (CC 91)"),
    ("cc:94", "Delay Send (CC 94)"),
    ("cc:93", "Chorus Send (CC 93)"),
    ("cc:10", "Stereo Pan (CC 10)"),
    ("cc:73", "Attack (CC 73)"),
    ("cc:75", "Decay (CC 75)"),
    ("cc:105", "Sustain (CC 105)"),
    ("cc:72", "Release (CC 72)"),
    ("cc:5", "Glide / Portamento (CC 5)"),
    ("cc:1", "Mod Wheel / MODW (CC 1)"),
    ("cc:11", "Expression / EXPR (CC 11)"),
    ("cc:7", "Track Level (CC 7)"),
    ("at", "Channel Aftertouch (AT)"),
    ("cc:16", "Engine Knob E1 (CC 16)"),
    ("cc:17", "Engine Knob E2 (CC 17)"),
    ("cc:18", "Engine Knob E3 (CC 18)"),
    ("cc:19", "Engine Knob E4 (CC 19)"),
    ("cc:20", "Engine Knob E5 (CC 20)"),
    ("cc:21", "Engine Knob E6 (CC 21)"),
    ("cc:22", "Engine Knob E7 (CC 22)"),
    ("cc:23", "Engine Knob E8 (CC 23)"),
]

MOD_SOURCES = [
    ("off", "Off"),
    ("y", "Y Height (up = high)"),
    ("x", "X Position (L → R)"),
    ("speed", "Movement Speed"),
    ("z", "Beam Spread (Z / dist)"),
    ("bright", "Brightness (peak)"),
    ("still", "Stillness Bloom"),
    ("whip", "Whip / Slash Surge"),
    ("dual_dist", "Dual-Torch Distance"),
]

MOD_TARGETS = [
    ("all", "All active tracks"),
    ("sparkle", "Sparkle / Harp / Arp"),
    ("pad", "Pad / Chords"),
    ("drone", "Drone / Bass"),
    ("lead", "Lead / Theremin"),
]

DEFAULT_MODS = [
    {"en": True, "src": "y", "dst": "cc:102", "target": "all", "lo": 26, "hi": 127, "inv": False},
    {"en": True, "src": "y", "dst": "cc:74", "target": "all", "lo": 32, "hi": 127, "inv": False},
    {"en": True, "src": "x", "dst": "cc:10", "target": "sparkle", "lo": 18, "hi": 110, "inv": False},
    {"en": True, "src": "speed", "dst": "cc:94", "target": "all", "lo": 24, "hi": 114, "inv": False},
    {"en": True, "src": "z", "dst": "cc:91", "target": "all", "lo": 34, "hi": 118, "inv": False},
    {"en": True, "src": "speed", "dst": "cc:73", "target": "sparkle", "lo": 0, "hi": 52, "inv": True},
]

# key: (kind, a, b, default)
SPEC = {
    "mode": ("choice", ["ambient", "harp", "arp", "theremin", "nature"], None, "ambient"),
    "progression": ("choice", list(PROGRESSIONS), None, "lydian_dream"),
    "voicing": ("choice", VOICINGS, None, "spread"),
    "scale": ("choice", list(SCALES), None, "lydian"),
    "root": ("int", 0, 11, 2),
    # JIANT FM output & multitrack routing
    "channel": ("int", 1, 16, 1),
    "multitrack": ("bool", None, None, False),
    "ch_drone": ("int", 1, 16, 1),
    "ch_pad": ("int", 1, 16, 2),
    "ch_sparkle": ("int", 1, 16, 3),
    "ch_lead": ("int", 1, 16, 4),
    "ch_perc": ("int", 1, 16, 5),
    "max_voices": ("int", 2, 20, 8),
    "release_tail": ("float", 0.0, 2.0, 0.35),
    "audio_profile": ("choice", ["aux", "speaker"], None, "aux"),
    "fm1_remote": ("bool", None, None, True),
    "fm1_remote_ch": ("int", 1, 16, 6),
    # Macros (0.5 = neutral preset balance)
    "macro_react": ("float", 0.0, 1.0, 0.55),
    "macro_lush": ("float", 0.0, 1.0, 0.55),
    "macro_motion": ("float", 0.0, 1.0, 0.55),
    "macro_space": ("float", 0.0, 1.0, 0.55),
    # Clock & groove
    "bpm": ("float", 45.0, 180.0, 96.0),
    "quantize": ("float", 0.0, 1.0, 0.25),
    "midi_clock": ("bool", None, None, True),
    # Expressive gestures & JIANT special FX
    "whip_enable": ("bool", None, None, True),
    "flash_accent": ("bool", None, None, True),
    "still_at": ("bool", None, None, True),
    "whip_drive": ("bool", None, None, True),
    "dual_torch": ("bool", None, None, True),
    # Tracking (sent to the phone)
    "thresh": ("int", 10, 240, 65),
    "flip_x": ("bool", None, None, False),
    "flip_y": ("bool", None, None, False),
    "facing": ("choice", ["environment", "user"], None, "environment"),
    "smooth": ("float", 0.0, 0.95, 0.42),
    "hyst": ("float", 0.0, 0.45, 0.16),
    "stealth": ("bool", None, None, False),
    # Drone / bass
    "drone": ("bool", None, None, True),
    "drone_oct": ("int", 1, 4, 1),
    "drone_fifth": ("bool", None, None, False),
    "drone_follow": ("bool", None, None, True),
    "drone_vel": ("int", 1, 127, 72),
    "drone_refresh": ("float", 0.0, 30.0, 0.0),
    # Pads / harmony
    "pad": ("bool", None, None, True),
    "pad_oct": ("int", 2, 5, 3),
    "pad_size": ("int", 2, 5, 3),
    "pad_vel": ("int", 1, 127, 58),
    "pad_strum": ("float", 0.0, 0.4, 0.055),
    "chord_zones": ("int", 2, 7, 5),
    "chord_hold": ("float", 0.0, 4.0, 0.22),
    "pad_release": ("float", 0.0, 20.0, 5.0),
    "pad_refresh": ("float", 0.0, 30.0, 0.0),
    "y_tension": ("bool", None, None, True),
    # Sparkles & motifs
    "sparkle": ("bool", None, None, True),
    "sparkle_rate": ("float", 0.0, 12.0, 2.0),
    "distance_pluck": ("float", 0.0, 1.0, 0.65),
    "motif_lock": ("float", 0.0, 1.0, 0.42),
    "sparkle_oct": ("int", 3, 7, 5),
    "sparkle_len": ("float", 0.05, 2.0, 0.28),
    "sparkle_vel": ("int", 1, 127, 78),
    "y_register": ("bool", None, None, True),
    "motion_boost": ("float", 0.0, 5.0, 2.2),
    # Echo & scale-safe shimmer (lightweight alongside JIANT hardware delay/reverb)
    "echo": ("bool", None, None, True),
    "echo_sync": ("choice", ["free", "1/4", "1/8", "1/8d", "1/16", "1/8t"], None, "1/8d"),
    "echo_time": ("float", 0.05, 2.0, 0.42),
    "echo_repeats": ("int", 0, 6, 2),
    "echo_fb": ("float", 0.1, 0.92, 0.62),
    "shimmer": ("float", 0.0, 1.0, 0.45),
    # Light Harp mode
    "harp_strings": ("int", 8, 24, 16),
    "harp_oct": ("int", 2, 5, 3),
    "harp_chord_only": ("bool", None, None, True),
    "harp_len": ("float", 0.1, 2.0, 0.55),
    # Groove Arp / Pulse mode
    "arp_pattern": ("choice", ["euclid", "up", "down", "updown", "converge", "motif"], None, "euclid"),
    "arp_subdiv": ("choice", ["1/4", "1/8", "1/8d", "1/16", "1/8t"], None, "1/16"),
    "arp_oct_span": ("int", 1, 3, 2),
    "arp_gate": ("float", 0.15, 0.95, 0.55),
    "arp_perc": ("bool", None, None, False),
    # Theremin++ mode
    "th_oct": ("int", 1, 6, 3),
    "th_range": ("int", 1, 4, 2),
    "th_slide": ("bool", None, None, True),
    "th_magnet": ("float", 0.0, 1.0, 0.65),
    "th_vibrato": ("float", 0.0, 1.0, 0.5),
    "th_harmony": ("bool", None, None, True),
    "bend_range": ("int", 1, 24, 2),
    "legato": ("bool", None, None, True),
    "bright_vel": ("bool", None, None, True),
    # Nature / Wildlife CV mode ("Sonic Binoculars")
    "nature_submode": ("choice", ["wildlife", "canopy", "ecology"], None, "wildlife"),
    "nature_cam": ("choice", ["auto", "cam:0", "cam:1", "cam:2", "phone"], None, "auto"),
    "nature_model": ("choice", ["c", "e"], None, "c"),
    "nature_ml": ("bool", None, None, True),
    "nature_conf": ("float", 0.15, 0.85, 0.35),
    "nature_pan_thresh": ("float", 0.6, 4.0, 1.65),
    "nature_space": ("float", 0.0, 1.0, 0.55),
    "nature_auto_mood": ("bool", None, None, True),
    "field_journal": ("bool", None, None, False),
}

PHONE_KEYS = ("thresh", "flip_x", "flip_y", "facing", "stealth", "dual_torch")

PRESETS = {
    "Glass Cathedral": dict(
        mode="ambient", progression="lydian_dream", voicing="spread", scale="lydian", root=2,
        bpm=92.0, quantize=0.2, drone=True, drone_oct=1, drone_fifth=False, drone_follow=True,
        pad=True, pad_oct=3, pad_size=3, pad_vel=58, chord_zones=5, chord_hold=0.22, pad_release=5.5,
        sparkle=True, sparkle_rate=2.0, distance_pluck=0.68, motif_lock=0.45, sparkle_oct=5,
        sparkle_len=0.28, sparkle_vel=78, motion_boost=2.2,
        echo=True, echo_sync="1/8d", echo_repeats=2, echo_fb=0.62, shimmer=0.45,
        whip_enable=True, flash_accent=True,
    ),
    "Blade Runner Noir": dict(
        mode="ambient", progression="blade_runner", voicing="spread", scale="minor", root=2,
        bpm=78.0, quantize=0.15, drone=True, drone_oct=1, drone_fifth=False, drone_follow=True,
        pad=True, pad_oct=3, pad_size=3, pad_vel=64, chord_zones=5, chord_hold=0.28, pad_release=7.5,
        sparkle=True, sparkle_rate=1.3, distance_pluck=0.55, motif_lock=0.55, sparkle_oct=4,
        sparkle_len=0.45, sparkle_vel=72, motion_boost=2.6,
        echo=True, echo_sync="1/8d", echo_repeats=2, echo_fb=0.68, shimmer=0.25,
        whip_enable=True, flash_accent=True, whip_drive=True,
    ),
    "Ghibli Harp": dict(
        mode="harp", progression="ghibli", voicing="lush", scale="major", root=5,
        bpm=100.0, quantize=0.0, drone=True, drone_oct=1, drone_fifth=False, drone_follow=True,
        pad=True, pad_oct=3, pad_size=3, pad_vel=48, chord_zones=5, pad_release=4.5,
        harp_strings=16, harp_oct=3, harp_chord_only=True, harp_len=0.6,
        echo=True, echo_sync="1/8d", echo_repeats=2, echo_fb=0.58, shimmer=0.4,
        whip_enable=True, flash_accent=True,
    ),
    "Jon Hopkins Pulse": dict(
        mode="arp", progression="cinematic_dark", voicing="spread", scale="minor", root=9,
        bpm=118.0, quantize=1.0, midi_clock=True,
        drone=True, drone_oct=1, drone_fifth=False, drone_follow=True, drone_vel=78,
        pad=True, pad_oct=3, pad_size=2, pad_vel=46, chord_zones=5, chord_hold=0.18, pad_release=2.5,
        arp_pattern="euclid", arp_subdiv="1/16", arp_oct_span=2, arp_gate=0.5, arp_perc=False,
        echo=True, echo_sync="1/8d", echo_repeats=1, echo_fb=0.55, shimmer=0.2,
        whip_enable=True, whip_drive=True,
    ),
    "Sakamoto Rain": dict(
        mode="ambient", progression="japanese_mist", voicing="quartal", scale="insen", root=2,
        bpm=84.0, quantize=0.1, drone=True, drone_oct=1, drone_fifth=False, drone_follow=False,
        pad=True, pad_oct=3, pad_size=3, pad_vel=50, chord_zones=5, chord_hold=0.3, pad_release=6.0,
        sparkle=True, sparkle_rate=2.4, distance_pluck=0.72, motif_lock=0.6, sparkle_oct=5,
        sparkle_len=0.22, sparkle_vel=68, motion_boost=2.0,
        echo=True, echo_sync="1/8t", echo_repeats=2, echo_fb=0.6, shimmer=0.5,
    ),
    "Liquid Theremin": dict(
        mode="theremin", progression="diatonic", scale="dorian", root=7,
        th_oct=3, th_range=2, th_slide=True, th_magnet=0.65, th_vibrato=0.55,
        th_harmony=True, bend_range=2, legato=True, bright_vel=True,
        drone=False, pad=False,
    ),
    "JIANT 4-Track Live": dict(
        mode="ambient", multitrack=True, ch_drone=1, ch_pad=2, ch_sparkle=3, ch_lead=4, ch_perc=5,
        progression="neo_soul", voicing="spread", scale="dorian", root=2,
        bpm=96.0, quantize=0.3, midi_clock=True,
        drone=True, drone_oct=1, drone_fifth=False, drone_follow=True, drone_vel=76,
        pad=True, pad_oct=3, pad_size=3, pad_vel=56, chord_zones=5, chord_hold=0.22, pad_release=5.0,
        sparkle=True, sparkle_rate=2.5, distance_pluck=0.75, motif_lock=0.45, sparkle_oct=5,
        sparkle_len=0.25, sparkle_vel=82, motion_boost=2.5,
        echo=True, echo_sync="1/8d", echo_repeats=2, echo_fb=0.62, shimmer=0.45,
    ),
    "Savanna Gold": dict(
        mode="nature", nature_submode="wildlife", progression="ghibli", voicing="spread", scale="major", root=5,
        bpm=88.0, quantize=0.15, drone=True, drone_oct=1, drone_fifth=False, drone_follow=True, drone_vel=68,
        pad=True, pad_oct=3, pad_size=3, pad_vel=56, pad_release=6.0, chord_zones=5,
        nature_space=0.55, nature_auto_mood=True, sparkle_oct=5, sparkle_len=0.35, sparkle_vel=70,
        echo=True, echo_sync="1/8d", echo_repeats=1, echo_fb=0.6, shimmer=0.42,
    ),
    "Waterhole Mist": dict(
        mode="nature", nature_submode="wildlife", progression="japanese_mist", voicing="quartal", scale="insen", root=2,
        bpm=76.0, quantize=0.05, drone=True, drone_oct=1, drone_fifth=False, drone_follow=False, drone_vel=62,
        pad=True, pad_oct=3, pad_size=3, pad_vel=48, pad_release=7.5, chord_zones=5,
        nature_space=0.72, nature_auto_mood=False, sparkle_oct=5, sparkle_len=0.28, sparkle_vel=64,
        echo=True, echo_sync="1/8t", echo_repeats=2, echo_fb=0.62, shimmer=0.55,
    ),
    "Canopy Harp": dict(
        mode="nature", nature_submode="canopy", progression="lydian_dream", voicing="spread", scale="lydian", root=2,
        bpm=94.0, quantize=0.0, drone=True, drone_oct=1, drone_fifth=False, drone_follow=True, drone_vel=64,
        pad=True, pad_oct=3, pad_size=3, pad_vel=46, pad_release=5.0, chord_zones=5,
        harp_strings=16, harp_oct=3, harp_chord_only=True, harp_len=0.62,
        nature_space=0.42, nature_auto_mood=True,
        echo=True, echo_sync="1/8d", echo_repeats=1, echo_fb=0.58, shimmer=0.45,
    ),
    "Bush Nocturne": dict(
        mode="nature", nature_submode="wildlife", progression="blade_runner", voicing="spread", scale="minor", root=2,
        bpm=74.0, quantize=0.1, drone=True, drone_oct=1, drone_fifth=False, drone_follow=True, drone_vel=72,
        pad=True, pad_oct=3, pad_size=3, pad_vel=60, pad_release=8.5, chord_zones=5,
        nature_space=0.64, nature_auto_mood=False, sparkle_oct=4, sparkle_len=0.48, sparkle_vel=68,
        echo=True, echo_sync="1/8d", echo_repeats=1, echo_fb=0.65, shimmer=0.3, whip_drive=True,
    ),
}

NATURE_VIBES = ["Savanna Gold", "Waterhole Mist", "Canopy Harp", "Bush Nocturne"]


def coerce_mods(raw) -> list[dict]:
    valid_srcs = {s[0] for s in MOD_SOURCES}
    valid_tgts = {t[0] for t in MOD_TARGETS}
    out = []
    src_list = raw if isinstance(raw, list) else DEFAULT_MODS
    for i in range(6):
        base = copy.deepcopy(DEFAULT_MODS[i])
        item = src_list[i] if i < len(src_list) and isinstance(src_list[i], dict) else {}
        base["en"] = bool(item.get("en", base["en"]))
        s = item.get("src", base["src"])
        base["src"] = s if s in valid_srcs else base["src"]
        d = str(item.get("dst", base["dst"]))
        if d == "at" or (d.startswith("cc:") and d[3:].isdigit() and 0 <= int(d[3:]) <= 127):
            base["dst"] = d
        t = item.get("target", base["target"])
        base["target"] = t if t in valid_tgts else base["target"]
        base["lo"] = clamp(item.get("lo", base["lo"]), 0, 127)
        base["hi"] = clamp(item.get("hi", base["hi"]), 0, 127)
        base["inv"] = bool(item.get("inv", base["inv"]))
        out.append(base)
    return out


def defaults() -> dict:
    s = {k: v[3] for k, v in SPEC.items()}
    s["mods"] = copy.deepcopy(DEFAULT_MODS)
    s["user_presets"] = {}
    return s


def coerce(k, v):
    if k == "mods":
        return coerce_mods(v)
    if k == "user_presets":
        return v if isinstance(v, dict) else {}
    kind, a, b, d = SPEC[k]
    try:
        if kind == "bool":
            return bool(v)
        if kind == "choice":
            return v if v in a else d
        if kind == "int":
            return max(a, min(b, int(round(float(v)))))
        if kind == "float":
            return max(a, min(b, float(v)))
    except (TypeError, ValueError):
        return d
    return d


# ---------------------------------------------------------- One-Euro Filter ---
class OneEuroFilter:
    """Adaptive low-pass filter: rock-steady when still, near-zero lag on fast whips."""

    def __init__(self):
        self.x_prev: float | None = None
        self.dx_prev: float = 0.0

    def reset(self, x: float | None = None):
        self.x_prev = x
        self.dx_prev = 0.0

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * max(1e-3, cutoff))
        return 1.0 / (1.0 + tau / max(1e-4, dt))

    def filter(self, x: float, dt: float, smooth: float, react: float = 0.5) -> float:
        if self.x_prev is None or smooth <= 0.001:
            self.x_prev = x
            self.dx_prev = 0.0
            return x
        # Map smooth (0..0.95) & react (0..1) to One-Euro min_cutoff and speed beta
        min_cut = max(0.35, (1.0 - smooth) * 6.5 * (0.6 + 0.9 * react))
        beta = (1.0 - smooth * 0.65) * 14.0 * (0.4 + 1.4 * react)
        d_alpha = self._alpha(2.0, dt)
        dx = (x - self.x_prev) / max(1e-4, dt)
        dx_hat = self.dx_prev + (dx - self.dx_prev) * d_alpha
        cutoff = min_cut + beta * abs(dx_hat)
        a = self._alpha(cutoff, dt)
        x_hat = self.x_prev + (x - self.x_prev) * a
        self.x_prev = x_hat
        self.dx_prev = dx_hat
        return x_hat


# ------------------------------------------------------------------- MIDI ---
class MidiOut:
    def __init__(self, port_hint=None, dry=False, verbose=False):
        self.dry = dry
        self.verbose = verbose or dry
        self.port = None
        self.port2 = None
        self.name = "(dry run: printing only)"
        self.name2 = ""
        self.journal = None  # optional FieldJournal hook
        if dry:
            return
        self._open_initial(port_hint)

    def list_ports(self) -> list[str]:
        if self.dry:
            return ["(dry run)"]
        try:
            import mido
            return list(mido.get_output_names())
        except Exception:
            return []

    def _open_initial(self, port_hint):
        import mido
        names = mido.get_output_names()
        if not names:
            sys.exit("No MIDI outputs found.\nIs the FM-1 plugged into the Mac over USB and switched on?")
        if port_hint:
            pick = next((n for n in names if port_hint.lower() in n.lower()), None)
            if not pick:
                sys.exit(f"No MIDI output matching '{port_hint}'. Available:\n  " + "\n  ".join(names))
        else:
            pick = next((n for n in names if any(h in n.lower() for h in FM1_HINTS)), None)
            if not pick:
                pick = names[0]
                print(f"!! Couldn't spot the FM-1 by name, using '{pick}'. Use --list / --port to choose.")
        self.port = mido.open_output(pick)
        self.name = pick

    def switch_port(self, name: str) -> bool:
        if self.dry or not name:
            return False
        try:
            import mido
            if name not in mido.get_output_names():
                return False
            old = self.port
            self.port = mido.open_output(name)
            self.name = name
            if old:
                try:
                    old.close()
                except Exception:
                    pass
            return True
        except Exception as e:
            print(f"!! couldn't switch MIDI port to '{name}': {e}")
            return False

    def set_secondary_port(self, name: str) -> bool:
        if self.port2:
            try:
                self.port2.close()
            except Exception:
                pass
            self.port2 = None
            self.name2 = ""
        if self.dry or not name or name == self.name:
            return True
        try:
            import mido
            if name not in mido.get_output_names():
                return False
            self.port2 = mido.open_output(name)
            self.name2 = name
            return True
        except Exception as e:
            print(f"!! couldn't open secondary MIDI port '{name}': {e}")
            return False

    def send(self, kind, **kw):
        if self.journal is not None and kind != "clock":
            self.journal.record_midi(kind, kw)
        if self.verbose and kind != "clock":
            print(f"  midi {kind:<14} {kw}")
        if self.dry:
            return
        import mido
        msg = mido.Message(kind, **kw)
        if self.port:
            try:
                self.port.send(msg)
            except Exception as e:
                print(f"!! MIDI send error: {e}")
        if self.port2:
            try:
                self.port2.send(msg)
            except Exception:
                pass

    def note_on(self, ch, n, v):
        self.send("note_on", channel=clamp(ch, 0, 15), note=clamp(n, 0, 127), velocity=clamp(v, 1, 127))

    def note_off(self, ch, n):
        self.send("note_off", channel=clamp(ch, 0, 15), note=clamp(n, 0, 127), velocity=0)

    def cc(self, ch, c, v):
        self.send("control_change", channel=clamp(ch, 0, 15), control=clamp(c, 0, 127), value=clamp(v, 0, 127))

    def bend(self, ch, v):
        self.send("pitchwheel", channel=clamp(ch, 0, 15), pitch=clamp(v, -8192, 8191))

    def aftertouch(self, ch, v):
        self.send("aftertouch", channel=clamp(ch, 0, 15), value=clamp(v, 0, 127))

    def clock(self):
        self.send("clock")

    def panic(self):
        if self.dry:
            if self.verbose:
                print("  midi panic")
            return
        import mido
        for ch in range(16):
            for p in (self.port, self.port2):
                if not p:
                    continue
                try:
                    p.send(mido.Message("control_change", channel=ch, control=64, value=0))
                    p.send(mido.Message("control_change", channel=ch, control=123, value=0))
                    p.send(mido.Message("pitchwheel", channel=ch, pitch=0))
                    p.send(mido.Message("aftertouch", channel=ch, value=0))
                except Exception:
                    pass


class MidiInRemote:
    """
    Optional bi-directional MIDI listener for JIANT FM backpack remote control.
    Select Track 6 (default fm1_remote_ch=6) on the FM-1 and tap:
      • C (pc 0): Mute / Resume audio
      • D (pc 2): Cycle Nature Vibe (Savanna Gold → Waterhole Mist → Canopy Harp → Bush Nocturne)
      • E (pc 4): Learn Ambient Wind baseline (4s)
      • F (pc 5): Toggle Pocket Speaker vs Aux/Headphones bass profile
    """

    def __init__(self, S: dict, on_action, port_hint: str | None = None, dry: bool = False):
        self.S = S
        self.on_action = on_action
        self.port = None
        self.name = ""
        if dry:
            return
        try:
            import mido
            names = mido.get_input_names()
            if not names:
                return
            pick = None
            if port_hint:
                pick = next((n for n in names if port_hint.lower() in n.lower()), None)
            if not pick:
                pick = next((n for n in names if any(h in n.lower() for h in FM1_HINTS)), None)
            if not pick:
                return
            self.port = mido.open_input(pick, callback=self._on_msg)
            self.name = pick
        except Exception:
            self.port = None

    def _on_msg(self, msg):
        if not self.S.get("fm1_remote"):
            return
        if msg.type != "note_on" or getattr(msg, "velocity", 0) <= 0:
            return
        want_ch = clamp(self.S.get("fm1_remote_ch", 6), 1, 16) - 1
        if msg.channel != want_ch:
            return
        pc = msg.note % 12
        if pc == 0:
            self.on_action("mute_toggle")
        elif pc == 2:
            self.on_action("cycle_nature_vibe")
        elif pc == 4:
            self.on_action("learn_wind")
        elif pc == 5:
            self.on_action("toggle_audio_profile")

    def close(self):
        if self.port:
            try:
                self.port.close()
            except Exception:
                pass
            self.port = None


# ---------------------------------------------- JIANT 8-Voice Pool Manager ---
VOICE_RANK = {
    "echo": 0,
    "perc": 1,
    "sparkle": 2,
    "harp": 2,
    "arp": 2,
    "harmony": 3,
    "lead": 4,
    "pad": 5,
    "drone": 6,
}


class GlobalVoices:
    """
    Global multi-track polyphony pool tuned for JIANT FM's 8 shared voices across tracks 1–6.
    - Tracks sounding notes by (channel, note).
    - Prevents low-priority sparkles/echoes from stealing pad or drone voices.
    - Tracks estimated hardware release tails so rapid bursts stay clean.
    """

    def __init__(self, midi: MidiOut, S: dict):
        self.midi, self.S = midi, S
        self.sounding: dict[tuple[int, int], dict] = {}
        self.releasing: dict[tuple[int, int], float] = {}
        self.tok = 0

    def ch_for(self, owner: str) -> int:
        if owner == "perc":
            return clamp(self.S["ch_perc"], 1, 16) - 1
        if not self.S["multitrack"]:
            return clamp(self.S["channel"], 1, 16) - 1
        if owner == "drone":
            return clamp(self.S["ch_drone"], 1, 16) - 1
        if owner == "pad":
            return clamp(self.S["ch_pad"], 1, 16) - 1
        if owner in ("lead", "harmony"):
            return clamp(self.S["ch_lead"], 1, 16) - 1
        return clamp(self.S["ch_sparkle"], 1, 16) - 1

    def active_channels(self) -> list[int]:
        if not self.S["multitrack"]:
            return [clamp(self.S["channel"], 1, 16) - 1]
        chs = {
            clamp(self.S["ch_drone"], 1, 16) - 1,
            clamp(self.S["ch_pad"], 1, 16) - 1,
            clamp(self.S["ch_sparkle"], 1, 16) - 1,
            clamp(self.S["ch_lead"], 1, 16) - 1,
        }
        return sorted(chs)

    def held_notes(self, ch: int, *owners: str) -> set[int]:
        owner_set = set(owners)
        return {n for (c, n), v in self.sounding.items() if c == ch and v["owner"] in owner_set}

    def prune_releasing(self, now: float | None = None):
        now = now or time.monotonic()
        expired = [k for k, exp in self.releasing.items() if exp <= now]
        for k in expired:
            del self.releasing[k]

    def voice_load(self, now: float | None = None) -> tuple[int, int]:
        now = now or time.monotonic()
        self.prune_releasing(now)
        active = len(self.sounding)
        rel = len([k for k in self.releasing if k not in self.sounding])
        return active, rel

    def headroom(self) -> int:
        return max(0, self.S["max_voices"] - len(self.sounding))

    def on(self, n: int, vel: int, owner: str, ch: int | None = None) -> int | None:
        now = time.monotonic()
        self.prune_releasing(now)
        n = clamp(n, 0, 127)
        c = self.ch_for(owner) if ch is None else clamp(ch, 0, 15)
        key = (c, n)
        my_rank = VOICE_RANK.get(owner, 2)

        # Protect higher-priority held note on the exact same (ch, note)
        existing = self.sounding.get(key)
        if existing:
            ex_rank = VOICE_RANK.get(existing["owner"], 2)
            if ex_rank > my_rank:
                # Never let a sparkle/echo steal and kill a currently held pad/drone note!
                return None
            self.midi.note_off(c, n)
            del self.sounding[key]

        # Enforce global polyphony cap (8 voices on JIANT FM)
        cap = self.S["max_voices"]
        while len(self.sounding) >= cap:
            # Only steal notes with rank <= my_rank so sparkles/echoes never starve pads/drone
            candidates = [k for k, v in self.sounding.items() if VOICE_RANK.get(v["owner"], 2) <= my_rank]
            if not candidates:
                return None  # Gracefully skip low-priority note rather than killing pad/drone!
            victim = min(candidates, key=lambda k: (VOICE_RANK.get(self.sounding[k]["owner"], 2), self.sounding[k]["t"]))
            self.midi.note_off(victim[0], victim[1])
            del self.sounding[victim]
            self.releasing.pop(victim, None)

        self.tok += 1
        self.releasing.pop(key, None)
        self.midi.note_on(c, n, clamp(vel, 1, 127))
        self.sounding[key] = {"tok": self.tok, "owner": owner, "t": now, "ch": c, "note": n}
        return self.tok

    def off(self, n: int, tok: int | None = None, ch: int | None = None):
        now = time.monotonic()
        tail = self.S["release_tail"]
        if ch is not None:
            keys = [(clamp(ch, 0, 15), clamp(n, 0, 127))]
        else:
            keys = [k for k in self.sounding if k[1] == n]
        for key in keys:
            v = self.sounding.get(key)
            if not v or (tok is not None and v["tok"] != tok):
                continue
            self.midi.note_off(key[0], key[1])
            del self.sounding[key]
            if tail > 0.01:
                self.releasing[key] = now + tail

    def off_owner(self, *owners: str):
        owner_set = set(owners)
        for (c, n), v in list(self.sounding.items()):
            if v["owner"] in owner_set:
                self.off(n, v["tok"], c)

    def all_off(self):
        for (c, n), v in list(self.sounding.items()):
            self.midi.note_off(c, n)
        self.sounding.clear()
        self.releasing.clear()
        self.midi.panic()


# --------------------------------------------------------------- Music Engine ---
class Engine:
    def __init__(self, midi: MidiOut, S: dict):
        self.midi, self.S = midi, S
        self.v = GlobalVoices(midi, S)
        self.brain = MelodicBrain()
        self.q: list = []
        self.qseq = 0
        self.gen = 0

        # Adaptive One-Euro filters for primary & secondary light beams
        self.flt_x = OneEuroFilter()
        self.flt_y = OneEuroFilter()
        self.flt_x2 = OneEuroFilter()
        self.flt_y2 = OneEuroFilter()

        # Optical & physics state
        self.last_frame = 0.0
        self.last_sim = 0.0
        self.frames: deque[float] = deque(maxlen=120)
        self.present = self.absent = 0
        self.on = False
        self.fx = self.fy = 0.5
        self.raw = None
        self.peak = 0.0
        self.z = 0.35  # normalized beam spread (0 = tight dot, 1 = wide wash)
        self.hue = 0.12
        self.vx = self.vy = 0.0
        self.speed = 0.0
        self.prev_speed = 0.0
        self.accel = 0.0
        self.dist_acc = 0.0
        self.still_t = 0.0
        self.still_bloom = 0.0
        self.whip_env = 0.0
        self.last_whip_t = 0.0
        self.gesture_badge = ""
        self.gesture_until = 0.0
        self.last_frame_t = 0.0

        # Secondary light (Dual-Torch)
        self.on2 = False
        self.fx2 = self.fy2 = 0.5
        self.z2 = 0.3
        self.speed2 = 0.0
        self.dist_acc2 = 0.0
        self.dual_dist = 0.0
        self.last_harp2 = -1

        # Precision clock & Tap Tempo
        self.taps: deque[float] = deque(maxlen=5)
        self.next_clock_t = time.monotonic()
        self.next_arp_t = time.monotonic()
        self.arp_step = 0

        # Live CC / Aftertouch cache + sweep test state
        self.cc_sent: dict[tuple[int, str], tuple[int, float]] = {}
        self.live_mods: list[dict] = []
        self.sweep_state: dict | None = None

        # Micro-vibrato state for Theremin++
        self.vib_anchor_x = 0.5
        self.vib_smooth = 0.0

        # Nature / Wildlife CV state
        self.muted = False
        self.cause_log: deque[dict] = deque(maxlen=8)
        self.nature_vibe_idx = 0
        self._nat_last_wind_t = 0.0
        self._nat_last_drop_t = 0.0
        self._nat_last_micro_t: dict[int, float] = {}
        self._nat_last_bird_t: dict[int, float] = {}
        self._nat_last_pan_log = 0.0
        self._nat_last_mask_log = 0.0
        self._nat_last_mood_t = 0.0
        self._nat_last_spotlight_id: int | None = None
        self._nat_had_wildlife = False
        self._nat_herd_t = 0.0
        self._nat_canopy_chord_t = 0.0
        self._nat_last_snap: dict = {}

        self.reset_music()

    def reset_music(self):
        self.gen += 1
        self.brain.reset()
        self.lead = None
        self.lead_tok = None
        self.lead_ch = None
        self.harm = None
        self.harm_tok = None
        self.harm_ch = None
        self.idx = -1
        self.last_bend = 0
        self.zone = -1
        self.pending_zone = -1
        self.pending_since = 0.0
        self.zone_t = 0.0
        self.chord_info: dict = {}
        self.chord: list[int] = []
        self.pad: dict[tuple[int, int], int] = {}
        self.pad_gen = 0
        self.pad_release_at = None
        self.pad_refresh_at = None
        self.drone: dict[tuple[int, int], int] = {}
        self.drone_refresh_at = None
        self.harp_notes: list[int] = []
        self.last_harp_idx = -1
        self.harp_cool: dict[int, float] = {}
        self.harp_plucks: deque[tuple[int, float]] = deque(maxlen=16)
        self.arp_step = 0
        self.cc_sent.clear()

    def panic(self):
        self.v.all_off()
        self.reset_music()
        self.q.clear()

    # ---- Macro helpers (0.5 = 1.0x neutral)
    def _m_react(self) -> float:
        return 0.45 + 1.35 * self.S["macro_react"]

    def _m_lush(self) -> float:
        return 0.4 + 1.2 * self.S["macro_lush"]

    def _m_motion(self) -> float:
        return 0.35 + 1.5 * self.S["macro_motion"]

    def _m_space(self) -> float:
        return 0.35 + 1.3 * self.S["macro_space"]

    # ---- Scheduling
    def at(self, delay: float, fn):
        g = self.gen
        self.qseq += 1
        heapq.heappush(self.q, (time.monotonic() + max(0.0, delay), self.qseq, g, fn))

    def play_for(self, n: int, vel: int, dur: float, owner: str, ch: int | None = None):
        c = self.v.ch_for(owner) if ch is None else ch
        tok = self.v.on(n, vel, owner, ch=c)
        if tok is not None:
            self.at(dur, lambda n=n, tok=tok, c=c: self.v.off(n, tok, c))
        return tok

    def _badge(self, text: str, dur: float = 0.75):
        self.gesture_badge = text
        self.gesture_until = time.monotonic() + dur

    # ---- Musical helpers
    @property
    def scale(self) -> list[int]:
        if self.chord_info and self.chord_info.get("scale_iv"):
            return self.chord_info["scale_iv"]
        return SCALES.get(self.S["scale"], SCALES["lydian"])

    def brightness(self) -> float:
        t = self.S["thresh"]
        return max(0.0, min(1.0, (self.peak - t) / max(1, 255 - t)))

    def echo_delay_s(self) -> float:
        sync = self.S["echo_sync"]
        if sync == "free" or sync not in SUBDIV_BEATS:
            return self.S["echo_time"]
        return SUBDIV_BEATS[sync] * (60.0 / max(40.0, self.S["bpm"]))

    def tap_tempo(self) -> float:
        now = time.monotonic()
        if self.taps and now - self.taps[-1] > 2.2:
            self.taps.clear()
        self.taps.append(now)
        if len(self.taps) >= 2:
            intervals = [self.taps[i] - self.taps[i - 1] for i in range(1, len(self.taps))]
            avg = sum(intervals) / len(intervals)
            if avg > 0.25:
                bpm = max(45.0, min(180.0, round(60.0 / avg, 1)))
                self.S["bpm"] = bpm
        return self.S["bpm"]

    def trigger_cc_sweep(self, slot_idx: int):
        mods = self.S.get("mods", DEFAULT_MODS)
        if not (0 <= slot_idx < len(mods)):
            return
        m = mods[slot_idx]
        self.sweep_state = {
            "slot": slot_idx,
            "dst": m["dst"],
            "target": m["target"],
            "lo": m["lo"],
            "hi": m["hi"],
            "t0": time.monotonic(),
            "dur": 1.6,
        }
        self._badge(f"SWEEP {m['dst'].upper()}", 1.6)

    # ---- Incoming optical frames (from iPhone OR Mac trackpad simulation)
    def frame(self, f: dict, is_sim: bool = False):
        now = time.monotonic()
        if is_sim:
            self.last_sim = now
        elif now - self.last_sim < 0.35:
            # User is actively dragging on the Mac wall canvas; yield briefly
            return

        if not is_sim:
            self.last_frame = now
            self.frames.append(now)

        found = bool(f.get("f"))
        try:
            x = max(0.0, min(1.0, float(f.get("x", 0.5))))
            y = max(0.0, min(1.0, float(f.get("y", 0.5))))
            p = float(f.get("p", 0))
            area = float(f.get("a", f.get("area", 0.04)))
            hue = float(f.get("h", f.get("hue", 0.12)))
        except (TypeError, ValueError):
            return

        self.peak = p
        self.hue = hue
        self.raw = (x, y) if found else None

        # Normalize beam area into Z (0 = tight close laser dot, 1 = wide distant beam)
        z_raw = max(0.0, min(1.0, (math.sqrt(max(0.0, area)) - 0.04) / 0.30))

        # Asymmetric fast onset gate: 1 strong frame = instant attack!
        strong = found and (is_sim or p >= self.S["thresh"] + 16)
        if found:
            self.present += 1
            self.absent = 0
        else:
            self.absent += 1
            self.present = 0

        if not self.on and (strong or self.present >= 2):
            self.on = True
            self.flt_x.reset(x)
            self.flt_y.reset(y)
            self.fx, self.fy = x, y
            self.z = z_raw
            self.vx = self.vy = self.speed = self.prev_speed = self.accel = 0.0
            self.dist_acc = 0.0
            self.still_t = 0.0
            self.still_bloom = 0.0
            self.vib_anchor_x = x
            self.idx = -1
            self.last_harp_idx = -1
            self.light_on()
        elif self.on and (self.absent >= 2 or (is_sim and not found)):
            self.on = False
            self.on2 = False
            self.light_off()

        if self.on and found:
            dt = max(0.004, min(0.1, now - self.last_frame_t)) if self.last_frame_t else 0.0167
            # Pre-filter instant velocity for snappy whip/flick detection
            old_fx, old_fy = self.fx, self.fy
            nx = self.flt_x.filter(x, dt, self.S["smooth"], self.S["macro_react"])
            ny = self.flt_y.filter(y, dt, self.S["smooth"], self.S["macro_react"])
            dx, dy = nx - old_fx, ny - old_fy
            step_d = math.hypot(dx, dy)
            raw_vx, raw_vy = dx / dt, dy / dt
            inst_speed = step_d / dt

            # Blend fast attack / smooth release on speed so whips pop immediately
            sp_alpha = 0.55 if inst_speed > self.speed else 0.22
            self.prev_speed = self.speed
            self.speed += (min(inst_speed, 6.0) - self.speed) * sp_alpha
            self.vx += (raw_vx - self.vx) * 0.45
            self.vy += (raw_vy - self.vy) * 0.45
            self.accel = (self.speed - self.prev_speed) / dt
            self.z += (z_raw - self.z) * 0.20
            self.fx, self.fy = nx, ny
            self.dist_acc += step_d

            # Stillness bloom tracker
            if self.speed < 0.14:
                self.still_t += dt
                self.still_bloom = min(1.0, max(0.0, (self.still_t - 0.35) / 2.2))
            else:
                self.still_t = max(0.0, self.still_t - dt * 3.0)
                self.still_bloom = max(0.0, self.still_bloom - dt * 1.4)

            # Whip / Slash gesture detection
            whip_thresh = max(1.1, 2.35 / self._m_react())
            if self.S["whip_enable"] and (self.speed > whip_thresh and self.accel > 3.5) and (now - self.last_whip_t > 0.36):
                self.last_whip_t = now
                self.whip_env = 1.0
                self.on_whip()

            # Optional 2nd blob (Dual-Torch)
            self._handle_second_blob(f.get("blobs"), dt)

            self.update(old_fx, old_fy, dt)

        self.last_frame_t = now

    def _handle_second_blob(self, blobs, dt: float):
        if not self.S["dual_torch"] or not isinstance(blobs, list) or len(blobs) < 2:
            self.on2 = False
            self.dual_dist = 0.0
            self.last_harp2 = -1
            return
        b2 = blobs[1]
        try:
            x2 = max(0.0, min(1.0, float(b2.get("x", 0.5))))
            y2 = max(0.0, min(1.0, float(b2.get("y", 0.5))))
            a2 = float(b2.get("a", 0.04))
        except (TypeError, ValueError):
            self.on2 = False
            return
        if not self.on2:
            self.on2 = True
            self.flt_x2.reset(x2)
            self.flt_y2.reset(y2)
            self.fx2, self.fy2 = x2, y2
            self.dist_acc2 = 0.0
            self.last_harp2 = -1
            self._badge("2-TORCH", 1.1)
        old_x2, old_y2 = self.fx2, self.fy2
        self.fx2 = self.flt_x2.filter(x2, dt, self.S["smooth"] * 0.85, self.S["macro_react"])
        self.fy2 = self.flt_y2.filter(y2, dt, self.S["smooth"] * 0.85, self.S["macro_react"])
        d2 = math.hypot(self.fx2 - old_x2, self.fy2 - old_y2)
        self.speed2 += (min(d2 / dt, 6.0) - self.speed2) * 0.4
        self.dist_acc2 += d2
        self.z2 = max(0.0, min(1.0, (math.sqrt(max(0.0, a2)) - 0.04) / 0.30))
        self.dual_dist = min(1.0, math.hypot(self.fx2 - self.fx, self.fy2 - self.fy) * 1.25)

        # Second torch plays independent harp/sparkles!
        if self.S["mode"] == "harp":
            self._harp_strum_beam(old_x2, self.fx2, self.fy2, self.speed2, is_second=True)
        elif self.S["mode"] in ("ambient", "arp") and self.dist_acc2 >= 0.065 / self._m_react():
            self.dist_acc2 = 0.0
            self.spawn_sparkle(fx_override=self.fx2, fy_override=self.fy2, accent=1.08)

    def light_on(self):
        self.pad_release_at = None
        if self.S["flash_accent"] and self.S["mode"] in ("ambient", "harp", "arp"):
            self._badge("FLASH", 0.45)
            # Ensure we have an active chord immediately for the onset accent
            self._ensure_chord_for_pos(self.fx, self.fy, immediate=True)
            if self.S["mode"] == "ambient" and self.S["sparkle"]:
                self.spawn_sparkle(accent=1.18)
            elif self.S["mode"] == "harp":
                self._harp_pluck_at(self.fx, self.fy, vel_boost=1.15)
            elif self.S["mode"] == "arp":
                self.next_arp_t = time.monotonic()  # Instant downbeat!

    def light_off(self):
        self.still_t = 0.0
        self.still_bloom = 0.0
        if self.S["mode"] == "theremin":
            self.release_lead(reset_bend=True)
        else:
            self.pad_release_at = time.monotonic() + self.S["pad_release"]
        # Release Aftertouch cleanly when light disappears
        if self.S["still_at"]:
            for ch in self.v.active_channels():
                self._send_dest(ch, "at", 0, force=True)

    def on_whip(self):
        self._badge("WHIP", 0.65)
        if self.S["mode"] == "theremin":
            return
        if not self.chord_info:
            self._ensure_chord_for_pos(self.fx, self.fy, immediate=True)
        if self.S["mode"] in ("ambient", "harp", "arp"):
            ascending = self.vy <= 0.15  # upward or horizontal whips sweep up; downward sweeps down
            octv = self.S["sparkle_oct"] + (round((1 - self.fy) * 2) - 1 if self.S["y_register"] else 0)
            target = 12 * (octv + 1) + self.S["root"]
            ch_sp = self.v.ch_for("sparkle")
            avoid = self.v.held_notes(ch_sp, "drone", "pad")
            count = clamp(round(3 * self._m_motion()), 2, 5)
            notes = self.brain.sweep_notes(
                self.S["root"], self.scale, self.chord_info.get("chord_pcs", set()),
                target, ascending=ascending, count=count, avoid_notes=avoid,
            )
            vel_base = clamp(self.S["sparkle_vel"] * 1.15, 30, 127)
            dur = max(0.16, self.S["sparkle_len"] * 0.9)
            for i, n in enumerate(notes):
                v = clamp(vel_base - i * 5, 25, 127)
                delay = i * 0.042
                if delay == 0:
                    self.play_for(n, v, dur, "sparkle")
                else:
                    self.at(delay, lambda n=n, v=v, dur=dur: self.play_for(n, v, dur, "sparkle"))
            # Add one lush scale-safe shimmer tail at the peak of the whip
            if notes and self.S["echo"] and self.S["shimmer"] > 0.1:
                peak_n = scale_shimmer_note(notes[-1], self.S["root"], self.scale, self.chord_info.get("chord_pcs"))
                self.at(self.echo_delay_s(), lambda n=peak_n: self.play_for(n, clamp(vel_base * 0.65, 16, 110), dur * 1.2, "echo"))
        # Optional DRUM-X kinetic accent hit
        if self.S["arp_perc"]:
            self.play_for(42, clamp(65 + self.speed * 15, 40, 118), 0.08, "perc")

    def update(self, old_fx: float, old_fy: float, dt: float):
        self.send_mods()
        mode = self.S["mode"]
        if mode == "theremin":
            self.theremin_update(dt)
        elif mode == "harp":
            self.harp_update(old_fx)
        elif mode == "arp":
            self.arp_update()
        else:
            self.ambient_update()

    # ---- JIANT FM Multi-CC & Aftertouch Modulation Matrix
    def _mod_source_val(self, src: str) -> float:
        if src == "y":
            return 1.0 - self.fy
        if src == "x":
            return self.fx
        if src == "speed":
            return min(1.0, self.speed / 2.2)
        if src == "z":
            return self.z
        if src == "bright":
            return self.brightness()
        if src == "still":
            return self.still_bloom
        if src == "whip":
            return self.whip_env
        if src == "dual_dist":
            return self.dual_dist if self.on2 else 0.0
        return 0.0

    def _target_channels(self, target: str) -> list[int]:
        if not self.S["multitrack"]:
            return [self.v.ch_for("pad")]
        if target == "all":
            return self.v.active_channels()
        if target == "sparkle":
            return [self.v.ch_for("sparkle")]
        if target == "pad":
            return [self.v.ch_for("pad")]
        if target == "drone":
            return [self.v.ch_for("drone")]
        if target == "lead":
            return [self.v.ch_for("lead")]
        return [self.v.ch_for("pad")]

    def _send_dest(self, ch: int, dst: str, val: int, force: bool = False):
        val = clamp(val, 0, 127)
        now = time.monotonic()
        key = (ch, dst)
        prev = self.cc_sent.get(key)
        if not force and prev is not None:
            pv, pt = prev
            if pv == val:
                return
            if now - pt < 0.018 and abs(val - pv) < 6:
                return
        if dst == "at":
            self.midi.aftertouch(ch, val)
        elif dst.startswith("cc:"):
            self.midi.cc(ch, int(dst[3:]), val)
        self.cc_sent[key] = (val, now)

    def send_mods(self):
        # If running a 1-click CC sweep test, isolate it cleanly for MIDI Learn / auditioning
        if self.sweep_state:
            return
        mods = self.S.get("mods", DEFAULT_MODS)
        space_m = self._m_space()
        live = []
        for idx, m in enumerate(mods):
            if not m.get("en") or m.get("src") == "off":
                live.append({"dst": m.get("dst", ""), "val": 0, "en": False})
                continue
            raw = self._mod_source_val(m["src"])
            if m.get("inv"):
                raw = 1.0 - raw
            lo, hi = m["lo"], m["hi"]
            # Gentle pan safety when sharing single track so sub-bass stays centered enough
            if m["dst"] == "cc:10" and not self.S["multitrack"]:
                lo = max(lo, 34)
                hi = min(hi, 94)
            # Space macro scales reverb/delay/chorus sends cleanly
            if m["dst"] in ("cc:91", "cc:93", "cc:94"):
                hi = clamp(round(lo + (hi - lo) * space_m), 0, 127)
            val = clamp(round(lo + raw * (hi - lo)), 0, 127)
            for ch in self._target_channels(m["target"]):
                self._send_dest(ch, m["dst"], val)
            live.append({"dst": m["dst"], "val": val, "en": True})
        self.live_mods = live

        # Stillness Bloom -> Channel Aftertouch (wakes up JIANT MOD matrix!)
        if self.S["still_at"]:
            at_val = clamp(round(self.still_bloom * 105 * self._m_lush()), 0, 127)
            for ch in self.v.active_channels():
                self._send_dest(ch, "at", at_val)

        # Whip Surge -> subtle JIANT Drive (CC 104)
        if self.S["whip_drive"] and self.whip_env > 0.01:
            drv = clamp(round(self.whip_env * 88 * self._m_react()), 0, 127)
            for ch in self._target_channels("sparkle"):
                self._send_dest(ch, "cc:104", drv)

    # ---- Harmony / Chords / Drone
    def _ensure_chord_for_pos(self, fx: float, fy: float, immediate: bool = False):
        zones = self.S["chord_zones"]
        h = self.S["hyst"]
        # In Light Harp mode, Y picks the chord band (bottom->top) while X strums strings!
        axis = (1.0 - fy) if self.S["mode"] == "harp" else fx
        p = min(zones - 1e-6, max(0.0, axis * zones))
        z = self.zone
        if z < 0 or z >= zones or p < z - h or p > z + 1 + h:
            z = int(p)
        now = time.monotonic()

        pad_enabled = self.S["pad"]
        if immediate or not self.chord_info or (pad_enabled and not self.pad):
            self.set_chord(z, fire_pad=pad_enabled)
            return

        if z != self.zone:
            if z != self.pending_zone:
                self.pending_zone = z
                self.pending_since = now
            # Velocity-gated dwell: slow movement commits quickly; fast whips glide past cleanly!
            dwell = max(0.06, self.S["chord_hold"] / self._m_react())
            settled = (self.speed < 0.85 and (now - self.pending_since) >= dwell) or (now - self.pending_since >= dwell * 2.0)
            if settled:
                self.set_chord(z, fire_pad=pad_enabled)
        else:
            self.pending_zone = z

    def set_chord(self, z: int, fire_pad: bool = True):
        y_tens = (1.0 - self.fy) * self._m_lush() if self.S["y_tension"] else 0.45
        info = build_chord(
            zone_idx=z,
            root=self.S["root"],
            scale_name=self.S["scale"],
            progression=self.S["progression"],
            voicing=self.S["voicing"],
            pad_oct=self.S["pad_oct"],
            pad_size=self.S["pad_size"],
            y_tension=max(0.0, min(1.0, y_tens)),
            prev_chord=self.chord,
        )
        self.chord_info = info
        new_notes = info["notes"]
        self.chord = new_notes
        self.zone = z
        self.pending_zone = z
        self.zone_t = time.monotonic()

        # Rebuild Light Harp strings to stay locked to the new chord!
        if self.S["mode"] == "harp":
            self.harp_notes = build_harp_strings(
                self.S["harp_strings"], self.S["root"], self.scale,
                info["chord_pcs"], self.S["harp_oct"], self.S["harp_chord_only"],
            )

        if not fire_pad:
            return

        ch_pad = self.v.ch_for("pad")
        new_keys = {(ch_pad, n) for n in new_notes}
        old_keys = set(self.pad)
        for key in old_keys - new_keys:
            tok = self.pad.pop(key)
            self.v.off(key[1], tok, key[0])

        self.pad_gen += 1
        g = self.pad_gen
        adds = [n for n in new_notes if (ch_pad, n) not in self.pad]
        base_vel = clamp(self.S["pad_vel"] * (0.85 + 0.25 * self._m_lush()), 12, 127)
        for i, n in enumerate(adds):
            delay = i * self.S["pad_strum"] * random.uniform(0.75, 1.25)
            vel = clamp(base_vel * random.uniform(0.88, 1.08), 1, 127)

            def strike(n=n, vel=vel, g=g, ch_pad=ch_pad):
                if g == self.pad_gen and self.S["pad"]:
                    tok = self.v.on(n, vel, "pad", ch=ch_pad)
                    if tok is not None:
                        self.pad[(ch_pad, n)] = tok

            if delay <= 0.001:
                strike()
            else:
                self.at(delay, strike)
        self.pad_refresh_at = (time.monotonic() + self.S["pad_refresh"]) if self.S["pad_refresh"] else None

    def release_pad(self):
        self.pad_gen += 1
        for (c, n), tok in list(self.pad.items()):
            self.v.off(n, tok, c)
        self.pad.clear()
        self.pad_release_at = None
        self.zone = -1

    def drone_wanted(self) -> list[tuple[int, int]]:
        if self.S["mode"] == "theremin" or not self.S["drone"] or self.muted:
            return []
        # In Nature mode, keep drone gently quiet when muted or pure sparse silence with no presence
        if self.S["mode"] == "nature" and self.S["nature_space"] > 0.85 and not self._nat_had_wildlife:
            return []
        ch = self.v.ch_for("drone")
        if self.S["drone_follow"] and self.chord_info:
            bass_pc = self.chord_info["bass_pc"]
        else:
            bass_pc = self.S["root"]
        octv = self.S["drone_oct"]
        # FM-1 built-in pocket speaker rolls off below ~70 Hz; lift bass octave so it sounds full!
        if self.S["audio_profile"] == "speaker":
            octv = max(2, octv)
        base = 12 * (octv + 1)
        r = base + bass_pc
        if r - (base + self.S["root"]) > 7:
            r -= 12
        r = clamp(r, 24, 62)
        if self.S["drone_fifth"]:
            return [(ch, r), (ch, clamp(r + 7, 24, 69))]
        return [(ch, r)]

    # ---- Ambient++ Mode
    def ambient_update(self):
        self._ensure_chord_for_pos(self.fx, self.fy, immediate=False)

        # Deterministic spatial distance-to-note plucking!
        # Moving the torch physically bows/plucks notes with ZERO coin-flip wait.
        dp = self.S["distance_pluck"]
        if self.S["sparkle"] and dp > 0.02:
            step_dist = max(0.022, (0.16 - 0.125 * dp) / (self._m_react() * (0.7 + 0.5 * self._m_motion())))
            if self.dist_acc >= step_dist:
                self.dist_acc = 0.0
                self._schedule_quantized_sparkle()

    def _schedule_quantized_sparkle(self):
        q = self.S["quantize"]
        if q <= 0.05:
            self.spawn_sparkle()
            return
        # Gently nudge note onset toward the next 1/16 grid boundary proportional to quantize
        step_s = 0.25 * (60.0 / max(40.0, self.S["bpm"]))
        now = time.monotonic()
        rem = step_s - (now % step_s)
        delay = rem * q if rem < step_s * 0.85 else 0.0
        if delay <= 0.008:
            self.spawn_sparkle()
        else:
            self.at(delay, self.spawn_sparkle)

    def spawn_sparkle(self, fx_override: float | None = None, fy_override: float | None = None, accent: float = 1.0):
        fy = self.fy if fy_override is None else fy_override
        b = self.brightness()
        octv = self.S["sparkle_oct"]
        if self.S["y_register"]:
            octv += round((1.0 - fy) * 2.0) - 1
        target_midi = 12 * (octv + 1) + self.S["root"] + (1.0 - fy) * 5.0
        ch_sp = self.v.ch_for("sparkle")
        avoid = self.v.held_notes(ch_sp, "drone", "pad")
        chord_pcs = self.chord_info.get("chord_pcs", set()) if self.chord_info else set()

        n = self.brain.next_note(
            root=self.S["root"],
            scale_iv=self.scale,
            chord_pcs=chord_pcs,
            target_midi=target_midi,
            vy=self.vy,
            motif_lock=self.S["motif_lock"],
            avoid_notes=avoid,
            lo=45,
            hi=104,
        )
        speed_boost = min(0.28, self.speed * 0.12)
        vel = clamp(self.S["sparkle_vel"] * (0.62 + 0.32 * b + speed_boost) * accent * random.uniform(0.86, 1.08), 16, 127)
        dur = self.S["sparkle_len"] * random.uniform(0.78, 1.22)
        self.play_for(n, vel, dur, "sparkle", ch=ch_sp)

        # Lightweight, scale-safe Shimmer / Echo (respects JIANT's 8-voice pool!)
        if self.S["echo"] and self.S["echo_repeats"] > 0:
            delay_s = self.echo_delay_s()
            shimmer_p = min(1.0, self.S["shimmer"] * self._m_space())
            for k in range(1, self.S["echo_repeats"] + 1):
                ev = vel * (self.S["echo_fb"] ** k)
                if ev < 12:
                    break
                do_shim = random.random() < shimmer_p

                def fire_echo(orig_n=n, ev=ev, dur=dur, do_shim=do_shim, ch_sp=ch_sp):
                    # Re-harmonize echo to the CURRENT chord & scale so tails never clash!
                    if self.v.headroom() < 1:
                        return
                    cur_pcs = self.chord_info.get("chord_pcs", set()) if self.chord_info else set()
                    en = scale_shimmer_note(orig_n, self.S["root"], self.scale, cur_pcs) if do_shim else snap_to_scale(orig_n, self.S["root"], self.scale, 42, 106)
                    if en in self.v.held_notes(ch_sp, "drone", "pad"):
                        return
                    self.play_for(en, clamp(ev, 10, 120), dur * 0.85, "echo", ch=ch_sp)

                self.at(k * delay_s, fire_echo)

    # ---- Light Harp (Strum) Mode
    def harp_update(self, old_fx: float):
        self._ensure_chord_for_pos(self.fx, self.fy, immediate=not bool(self.harp_notes))
        if not self.harp_notes:
            pcs = self.chord_info.get("chord_pcs", set()) if self.chord_info else set()
            self.harp_notes = build_harp_strings(
                self.S["harp_strings"], self.S["root"], self.scale,
                pcs, self.S["harp_oct"], self.S["harp_chord_only"],
            )
        self._harp_strum_beam(old_fx, self.fx, self.fy, self.speed, is_second=False)

    def _harp_strum_beam(self, old_x: float, new_x: float, fy: float, speed: float, is_second: bool = False):
        N = len(self.harp_notes)
        if N <= 0:
            return
        cur_idx = clamp(int(new_x * N), 0, N - 1)
        prev_idx = self.last_harp2 if is_second else self.last_harp_idx
        if prev_idx < 0:
            if is_second:
                self.last_harp2 = cur_idx
            else:
                self.last_harp_idx = cur_idx
            self._harp_pluck_idx(cur_idx, speed, 1.0)
            return
        if cur_idx == prev_idx:
            return
        step = 1 if cur_idx > prev_idx else -1
        crossed = list(range(prev_idx + step, cur_idx + step, step))
        if is_second:
            self.last_harp2 = cur_idx
        else:
            self.last_harp_idx = cur_idx
        # Pluck every crossed string with crisp micro-stagger so fast sweeps sound like a real harp!
        for k, idx in enumerate(crossed[:6]):
            delay = k * 0.014
            if delay == 0:
                self._harp_pluck_idx(idx, speed, 1.0)
            else:
                self.at(delay, lambda idx=idx, speed=speed: self._harp_pluck_idx(idx, speed, 1.0))

    def _harp_pluck_at(self, x: float, y: float, vel_boost: float = 1.0):
        if not self.harp_notes:
            pcs = self.chord_info.get("chord_pcs", set()) if self.chord_info else set()
            self.harp_notes = build_harp_strings(
                self.S["harp_strings"], self.S["root"], self.scale,
                pcs, self.S["harp_oct"], self.S["harp_chord_only"],
            )
        idx = clamp(int(x * len(self.harp_notes)), 0, len(self.harp_notes) - 1)
        self.last_harp_idx = idx
        self._harp_pluck_idx(idx, self.speed, vel_boost)

    def _harp_pluck_idx(self, idx: int, speed: float, vel_boost: float = 1.0):
        if not (0 <= idx < len(self.harp_notes)):
            return
        now = time.monotonic()
        if now - self.harp_cool.get(idx, 0.0) < 0.085:
            return
        self.harp_cool[idx] = now
        self.harp_plucks.append((idx, now))
        n = self.harp_notes[idx]
        ch = self.v.ch_for("harp")
        vel = clamp((52 + min(1.0, speed / 2.2) * 58 + self.brightness() * 18) * vel_boost, 24, 127)
        dur = self.S["harp_len"] * (0.75 + 0.5 * self.z)
        self.play_for(n, vel, dur, "harp", ch=ch)
        # Optional lightweight shimmer echo on bright plucks
        if self.S["echo"] and self.S["shimmer"] > 0.15 and random.random() < self.S["shimmer"] * 0.55 * self._m_space():
            en = scale_shimmer_note(n, self.S["root"], self.scale, self.chord_info.get("chord_pcs"))
            self.at(self.echo_delay_s(), lambda en=en, ev=clamp(vel * 0.58, 14, 100), dur=dur: self.play_for(en, ev, dur * 0.8, "echo", ch=ch))

    # ---- Groove Arp / Pulse Mode
    def arp_update(self):
        self._ensure_chord_for_pos(self.fx, self.fy, immediate=False)

    def _arp_tick(self, now: float):
        if self.S["mode"] != "arp":
            return
        sub_beats = SUBDIV_BEATS.get(self.S["arp_subdiv"], 0.25)
        step_dur = sub_beats * (60.0 / max(40.0, self.S["bpm"]))
        if now < self.next_arp_t:
            return
        # Advance phase-locked clock
        if now - self.next_arp_t > step_dur * 2.5:
            self.next_arp_t = now + step_dur
        else:
            self.next_arp_t += step_dur

        if not self.on:
            return

        if not self.chord_info:
            self._ensure_chord_for_pos(self.fx, self.fy, immediate=True)

        step = self.arp_step
        self.arp_step += 1

        # Y height controls both rhythmic density (Euclidean pulses) and octave span!
        height = 1.0 - self.fy
        pat = self.S["arp_pattern"]
        if pat == "euclid":
            pulses = clamp(round((4 + height * 10) * self._m_motion()), 2, 16)
            eu = euclidean_pattern(pulses, 16)
            if not eu[step % 16]:
                return

        # Build arp note pool from current chord across octave span
        chord_pcs = sorted(self.chord_info.get("chord_pcs", {(self.S["root"] + s) % 12 for s in self.scale[:3]}))
        base = 12 * (self.S["pad_oct"] + 1) + self.S["root"]
        octs = clamp(1 + round(height * self.S["arp_oct_span"]), 1, 3)
        pool = []
        for o in range(octs):
            for pc in sorted(chord_pcs, key=lambda p: (p - self.S["root"]) % 12):
                n = base + 12 * o + ((pc - self.S["root"]) % 12)
                if 36 <= n <= 104:
                    pool.append(n)
        pool = sorted(set(pool)) or [base]

        if pat == "down":
            note = pool[-(step % len(pool)) - 1]
        elif pat == "updown" and len(pool) > 1:
            cycle = pool + pool[-2:0:-1]
            note = cycle[step % len(cycle)]
        elif pat == "converge":
            order = []
            lo_i, hi_i = 0, len(pool) - 1
            while lo_i <= hi_i:
                order.append(pool[lo_i])
                if lo_i != hi_i:
                    order.append(pool[hi_i])
                lo_i += 1
                hi_i -= 1
            note = order[step % len(order)]
        elif pat == "motif":
            note = self.brain.next_note(
                self.S["root"], self.scale, self.chord_info.get("chord_pcs", set()),
                base + height * 16, self.vy, max(0.55, self.S["motif_lock"]),
            )
        else:
            note = pool[step % len(pool)]

        accent = 1.18 if (step % 4 == 0) else 0.92
        vel = clamp((60 + height * 28 + min(1.0, self.speed / 2.0) * 28) * accent, 24, 127)
        gate = max(0.04, step_dur * self.S["arp_gate"] * (0.65 + 0.6 * self.z))
        ch = self.v.ch_for("arp")
        self.play_for(note, vel, gate, "arp", ch=ch)

        # Kinetic ratchet when waving fast!
        if self.speed > 1.35 / self._m_react() and step_dur >= 0.09:
            ratchet_n = snap_to_scale(note + 12 if note + 12 <= 104 else note, self.S["root"], self.scale)
            self.at(step_dur * 0.5, lambda rn=ratchet_n, rv=clamp(vel * 0.78, 18, 118): self.play_for(rn, rv, gate * 0.5, "arp", ch=ch))

        # Optional JIANT DRUM-X pulse on Ch 5
        if self.S["arp_perc"]:
            if step % 4 == 0:
                self.play_for(36, clamp(68 + height * 32, 40, 112), 0.06, "perc")
            elif step % 4 == 2 and (height > 0.35 or self.speed > 0.6):
                self.play_for(42, clamp(52 + self.speed * 25, 30, 105), 0.05, "perc")
            elif self.speed > 1.2:
                self.play_for(39, clamp(48 + self.speed * 20, 30, 98), 0.05, "perc")

    # ---- Theremin++ (Expressive Solo) Mode
    def theremin_notes(self) -> list[int]:
        base = 12 * (self.S["th_oct"] + 1) + self.S["root"]
        n = len(self.scale) * self.S["th_range"]
        return [deg_note(base, self.scale, i) for i in range(n + 1)]

    def play_lead(self, n: int):
        ch = self.v.ch_for("lead")
        if n == self.lead and ch == self.lead_ch:
            return
        old, old_tok, old_ch = self.lead, self.lead_tok, self.lead_ch
        vel = 96
        if self.S["bright_vel"]:
            vel = clamp(round(44 + self.brightness() * 68 + min(15, self.speed * 8)), 24, 127)
        if old is not None and not self.S["legato"]:
            self.v.off(old, old_tok, old_ch)
        tok = self.v.on(n, vel, "lead", ch=ch)
        if old is not None and self.S["legato"] and (old != n or old_ch != ch):
            self.v.off(old, old_tok, old_ch)
        self.lead, self.lead_tok, self.lead_ch = n, tok, ch

    def _update_harmony(self, lead_n: int):
        ch = self.v.ch_for("harmony")
        height = 1.0 - self.fy
        if not self.S["th_harmony"] or height < 0.56:
            if self.harm is not None:
                self.v.off(self.harm, self.harm_tok, self.harm_ch)
                self.harm = self.harm_tok = self.harm_ch = None
            return
        # Harmony voice: scale 3rd below (or 5th below when very high)
        offset = -5 if height > 0.8 else -3
        hn = snap_to_scale(lead_n + offset, self.S["root"], self.scale, 36, 104)
        if hn == lead_n:
            return
        if hn != self.harm or ch != self.harm_ch:
            if self.harm is not None:
                self.v.off(self.harm, self.harm_tok, self.harm_ch)
            hvel = clamp(round(40 + (height - 0.55) * 120), 28, 105)
            tok = self.v.on(hn, hvel, "harmony", ch=ch)
            self.harm, self.harm_tok, self.harm_ch = hn, tok, ch

    def release_lead(self, reset_bend: bool = False):
        if self.lead is not None:
            self.v.off(self.lead, self.lead_tok, self.lead_ch)
        if self.harm is not None:
            self.v.off(self.harm, self.harm_tok, self.harm_ch)
        ch = self.lead_ch if self.lead_ch is not None else self.v.ch_for("lead")
        self.lead = self.lead_tok = self.lead_ch = None
        self.harm = self.harm_tok = self.harm_ch = None
        self.idx = -1
        if reset_bend and self.last_bend:
            self.midi.bend(ch, 0)
            self.last_bend = 0

    def theremin_update(self, dt: float):
        h = self.S["hyst"]
        ch = self.v.ch_for("lead")
        # Dynamic JIANT Glide (CC 5): slow slide = smooth glide; fast flick = crisp jump
        glide_val = clamp(round((1.0 - min(1.0, self.speed / 1.8)) * 42), 0, 56)
        self._send_dest(ch, "cc:5", glide_val)

        if self.S["th_slide"]:
            lo = 12 * (self.S["th_oct"] + 1) + self.S["root"]
            raw_pitch = lo + self.fx * 12 * self.S["th_range"]
            # Scale Magnet: gently pulls pitch toward nearest scale degree when moving slowly
            mag = self.S["th_magnet"]
            if mag > 0.01:
                nearest_s = snap_to_scale(round(raw_pitch), self.S["root"], self.scale, 24, 108)
                settle = max(0.0, 1.0 - self.speed * 0.65)
                pull = mag * settle * 0.88
                pitch = raw_pitch + (nearest_s - raw_pitch) * pull
            else:
                pitch = raw_pitch

            if self.idx < 0 or abs(pitch - self.idx) > 0.55 + h:
                self.idx = round(pitch)
            n = clamp(self.idx, 0, 127)
            self.play_lead(n)
            self._update_harmony(n)

            # Hand-wiggle vibrato via subtle pitch bend oscillation
            self.vib_anchor_x += (self.fx - self.vib_anchor_x) * min(1.0, dt * 3.5)
            wiggle = (self.fx - self.vib_anchor_x) * 18.0
            vib_semi = max(-0.45, min(0.45, wiggle)) * self.S["th_vibrato"] * (0.4 + 0.6 * self.still_bloom)
            total_bend_semi = (pitch - n) + vib_semi
            b = clamp(round(total_bend_semi / max(1, self.S["bend_range"]) * 8191), -8192, 8191)
            if abs(b - self.last_bend) > 20:
                self.midi.bend(ch, b)
                self.last_bend = b
        else:
            notes = self.theremin_notes()
            N = len(notes)
            p = min(N - 1e-6, max(0.0, self.fx * N))
            if self.idx < 0 or self.idx >= N or p < self.idx - h or p > self.idx + 1 + h:
                self.idx = int(p)
            n = notes[self.idx]
            self.play_lead(n)
            self._update_harmony(n)

    # ---- High-Precision Tick Loop (2 ms resolution)
    def tick(self, dt: float):
        now = time.monotonic()

        # 1. Drain scheduled events
        while self.q and self.q[0][0] <= now:
            _, _, g, fn = heapq.heappop(self.q)
            if g == self.gen:
                try:
                    fn()
                except Exception as e:
                    print(f"!! engine error: {e}")

        # 2. Decay whip surge envelope
        if self.whip_env > 0.001:
            self.whip_env = max(0.0, self.whip_env - dt * 1.45)

        # 3. Handle 1-click CC sweep / MIDI-Learn test
        if self.sweep_state:
            sw = self.sweep_state
            prog = (now - sw["t0"]) / sw["dur"]
            if prog >= 1.0:
                self.sweep_state = None
            else:
                tri = prog * 2.0 if prog < 0.5 else (1.0 - prog) * 2.0
                val = clamp(round(sw["lo"] + tri * (sw["hi"] - sw["lo"])), 0, 127)
                for ch in self._target_channels(sw["target"]):
                    self._send_dest(ch, sw["dst"], val)

        # 4. Precision 24 PPQN MIDI Clock out to JIANT FM
        if self.S["midi_clock"]:
            clock_period = 60.0 / (max(40.0, self.S["bpm"]) * 24.0)
            if now >= self.next_clock_t:
                self.midi.clock()
                if now - self.next_clock_t > 0.12:
                    self.next_clock_t = now + clock_period
                else:
                    self.next_clock_t += clock_period

        # 5. Phone silence timeout (skip if trackpad simulation is active)
        if self.on and (now - self.last_sim > 0.5) and (now - self.last_frame > 1.0):
            self.on = False
            self.on2 = False
            self.raw = None
            self.light_off()

        # 6. Groove Arp clock
        if self.S["mode"] == "arp":
            self._arp_tick(now)

        if self.S["mode"] == "theremin":
            return

        # 7. Drone / Bass layer (with smooth bass-following!)
        want = self.drone_wanted()
        if sorted(self.drone) != sorted(want):
            want_set = set(want)
            for key, tok in list(self.drone.items()):
                if key not in want_set:
                    self.v.off(key[1], tok, key[0])
                    del self.drone[key]
            for (c, n) in want:
                if (c, n) not in self.drone:
                    tok = self.v.on(n, self.S["drone_vel"], "drone", ch=c)
                    if tok is not None:
                        self.drone[(c, n)] = tok
            self.drone_refresh_at = now + self.S["drone_refresh"] if self.S["drone_refresh"] else None
        elif self.drone_refresh_at and now >= self.drone_refresh_at:
            for (c, n) in want:
                tok = self.v.on(n, self.S["drone_vel"], "drone", ch=c)
                if tok is not None:
                    self.drone[(c, n)] = tok
            self.drone_refresh_at = now + self.S["drone_refresh"] if self.S["drone_refresh"] else None

        # 8. Pad lifecycle
        pad_enabled = self.S["pad"]
        if self.pad_release_at and now >= self.pad_release_at:
            self.release_pad()
        if self.pad and self.pad_refresh_at and now >= self.pad_refresh_at:
            for (c, n) in list(self.pad):
                tok = self.v.on(n, clamp(self.S["pad_vel"] * 0.82, 1, 127), "pad", ch=c)
                if tok is not None:
                    self.pad[(c, n)] = tok
            self.pad_refresh_at = now + self.S["pad_refresh"] if self.S["pad_refresh"] else None
        if not pad_enabled and self.pad:
            self.release_pad()

        # 9. Ambient++ breathing sparkles (supplements distance-pluck when holding light still!)
        if self.S["mode"] == "ambient" and self.on and self.S["sparkle"] and self.S["sparkle_rate"] > 0 and not self.muted:
            rate = self.S["sparkle_rate"] * self._m_motion() * (0.35 + 0.65 * self.brightness())
            rate *= 1.0 + self.S["motion_boost"] * min(self.speed, 2.5)
            # Slightly calm random rate when distance_pluck is active and beam is moving
            if self.S["distance_pluck"] > 0.3 and self.speed > 0.25:
                rate *= 0.45
            if random.random() < rate * dt:
                self._schedule_quantized_sparkle()

    # ---- Nature / Wildlife CV Musical Brain ("Sonic Binoculars")
    def log_cause(self, kind: str, msg: str):
        stamp = time.strftime("%H:%M:%S")
        self.cause_log.appendleft({"t": stamp, "kind": kind, "msg": msg})

    def set_muted(self, muted: bool):
        self.muted = bool(muted)
        if self.muted:
            self.v.all_off()
            self.pad.clear()
            self.drone.clear()
            self._badge("MUTED", 1.5)
            self.log_cause("sys", "Audio muted (vision still running)")
        else:
            self._badge("LIVE", 0.9)
            self.log_cause("sys", "Audio resumed")

    def nature_update(self, snap: dict, raw_frame=None):
        """Translate a live NatureVisionPipeline snapshot into spacious, alive JIANT FM music."""
        self._nat_last_snap = snap
        if self.S["mode"] != "nature":
            return
        eco = snap.get("eco") or {}
        wl = snap.get("wildlife") or {}
        if not eco:
            return

        now = time.monotonic()
        space = self.S["nature_space"]
        sp_m = self._m_space()
        react_m = self._m_react()
        cam_state = eco.get("cam_state", "settled")
        wind = eco.get("wind") or {}
        color = eco.get("color") or {}
        strata = eco.get("strata") or {}

        # Update Panel HUD meters from ecology
        self.speed = min(3.5, float(wind.get("speed", 0.0)) * 1.4)
        self.z = float(color.get("luma", 0.5))

        if self.muted:
            return

        # Notify Control Center cleanly when companions/vehicles are masked out
        persons = wl.get("persons") or []
        vehicles = wl.get("vehicles") or []
        if (persons or vehicles) and (now - self._nat_last_mask_log > 8.0):
            self._nat_last_mask_log = now
            what = "Person" if persons else "Vehicle"
            self.log_cause("mask", f"{what} masked out (ignored)")

        # 1. Slow ecological Color / Light / Texture CC breathing (always smooth, never twitchy)
        warmth = float(color.get("warmth", 0.5))
        luma = float(color.get("luma", 0.5))
        edge = float(color.get("edge", 0.3))
        base_cut = clamp(round((34 + luma * 68) * (0.85 + 0.25 * self._m_lush())), 22, 124)
        chorus_val = clamp(round((18 + warmth * 68) * sp_m), 0, 120)
        e1_val = clamp(round(20 + edge * 75), 0, 118)
        for ch in self.v.active_channels():
            self._send_dest(ch, "cc:93", chorus_val)
            self._send_dest(ch, "cc:16", e1_val)

        # Optional automatic harmonic mood shift from daylight/golden-hour/dusk warmth
        if self.S["nature_auto_mood"] and not wl.get("spotlight") and (now - self._nat_last_mood_t > 22.0):
            target_prog = "blade_runner" if (warmth < 0.36 and luma < 0.42) else ("ghibli" if warmth > 0.58 else "lydian_dream")
            if target_prog != self.S["progression"] and self.S["progression"] in ("lydian_dream", "ghibli", "blade_runner"):
                self._nat_last_mood_t = now
                self.S["progression"] = target_prog
                self.log_cause("mood", f"Light warmth → {target_prog.replace('_', ' ')}")

        # 2. Pan-Guard: freeze foreground triggers while swinging camera to a new subject!
        if cam_state in ("panning", "settling"):
            if cam_state == "panning" and (now - self._nat_last_pan_log > 2.5):
                self._nat_last_pan_log = now
                self._badge("PANNING", 0.8)
                self.log_cause("pan", "Camera panning — holding softly into Reverb")
            for ch in self.v.active_channels():
                self._send_dest(ch, "cc:91", clamp(round(92 * sp_m), 40, 124))
            return

        # 3. Canopy Harp sub-mode (pointing straight up through trees while walking!)
        if self.S["nature_submode"] == "canopy":
            if not self.chord_info or (now - self._nat_canopy_chord_t > 9.0):
                self._nat_canopy_chord_t = now
                z_idx = int((warmth * self.S["chord_zones"])) % max(1, self.S["chord_zones"])
                self.set_chord(z_idx, fire_pad=self.S["pad"])
            if not self.harp_notes:
                pcs = self.chord_info.get("chord_pcs", set()) if self.chord_info else set()
                self.harp_notes = build_harp_strings(
                    self.S["harp_strings"], self.S["root"], self.scale,
                    pcs, self.S["harp_oct"], self.S["harp_chord_only"],
                )
            crossings = eco.get("canopy_crossings") or []
            if crossings:
                ch_h = self.v.ch_for("harp")
                self._send_dest(ch_h, "cc:102", base_cut)
                self._send_dest(ch_h, "cc:91", clamp(round(68 * sp_m), 25, 118))
                for idx in crossings[:3]:
                    if idx < len(self.harp_notes):
                        pan = clamp(round(20 + (idx / max(1, len(self.harp_notes) - 1)) * 88), 16, 112)
                        self._send_dest(ch_h, "cc:10", pan)
                        self._harp_pluck_idx(idx, 1.1, vel_boost=0.95)
                self.log_cause("canopy", f"Canopy sunbeams → plucked {len(crossings[:3])} string(s)")
            return

        # 4. WILDLIFE PRESENCE MODE (MegaDetector creatures!)
        spotlight = wl.get("spotlight") if self.S["nature_submode"] == "wildlife" else None
        birds = wl.get("birds") or [] if self.S["nature_submode"] == "wildlife" else []
        herd_count = int(wl.get("herd_count", 0)) if self.S["nature_submode"] == "wildlife" else 0
        self._nat_had_wildlife = bool(spotlight or birds)

        if spotlight is not None:
            cid = spotlight["id"]
            cx = float(spotlight["cx"])
            cy = float(spotlight["cy"])
            area = float(spotlight["area"])
            pres = float(spotlight["presence"])
            micro = float(spotlight["micro_motion"])
            sp_name = str(spotlight.get("species") or spotlight.get("kind") or "wildlife").upper()

            self.fx, self.fy = cx, cy
            self.pad_release_at = None

            # Proximity (box area) -> Filter warmth & Reverb intimacy!
            prox = min(1.0, math.sqrt(max(0.0, area)) / 0.36)
            cut_v = clamp(round(48 + prox * 66 + luma * 14), 28, 126)
            verb_v = clamp(round((112 - prox * 58) * sp_m), 24, 124)
            at_v = clamp(round(pres * 96 * self._m_lush()), 0, 122)
            for ch in self.v.active_channels():
                self._send_dest(ch, "cc:102", cut_v)
                self._send_dest(ch, "cc:74", clamp(cut_v + 6, 30, 127))
                self._send_dest(ch, "cc:91", verb_v)
                if self.S["still_at"]:
                    self._send_dest(ch, "at", at_v)

            # Spotlight X steers lush chord progression with slow organic dwell (~1.1s)
            zones = self.S["chord_zones"]
            target_z = clamp(int(cx * zones), 0, zones - 1)
            if not self.pad or self.zone < 0:
                self.set_chord(target_z, fire_pad=self.S["pad"])
                self._nat_last_spotlight_id = cid
                self._badge(sp_name, 1.0)
                self.log_cause("wildlife", f"{sp_name} #{cid} locked → {self.chord_info.get('label', '')} (prox {int(prox * 100)}%)")
            elif target_z != self.zone:
                if target_z != self.pending_zone:
                    self.pending_zone = target_z
                    self.pending_since = now
                elif now - self.pending_since >= 1.05:
                    self.set_chord(target_z, fire_pad=self.S["pad"])
                    self.log_cause("wildlife", f"{sp_name} #{cid} moved → {self.chord_info.get('label', '')}")
            elif cid != self._nat_last_spotlight_id:
                self._nat_last_spotlight_id = cid
                self._badge(sp_name, 0.9)
                self.log_cause("wildlife", f"Focus → {sp_name} #{cid} ({int(spotlight['conf'] * 100)}%)")

            # In-Box Micro-Motion (ear flick, chewing, tail swing, step!) -> resonant ornament
            micro_thresh = 0.18 + 0.16 * space
            micro_cool = (0.55 + 1.0 * space) / react_m
            if micro >= micro_thresh and (now - self._nat_last_micro_t.get(cid, 0.0) >= micro_cool):
                self._nat_last_micro_t[cid] = now
                ch_sp = self.v.ch_for("sparkle")
                pan = clamp(round(20 + cx * 88), 18, 110)
                self._send_dest(ch_sp, "cc:10", pan if self.S["multitrack"] else clamp(pan, 36, 92))
                self._send_dest(ch_sp, "cc:73", clamp(round((1.0 - micro) * 32), 0, 38))
                self._send_dest(ch_sp, "cc:94", clamp(round((34 + micro * 65) * sp_m), 18, 114))
                self.spawn_sparkle(fx_override=cx, fy_override=max(0.2, cy - 0.15), accent=0.85 + 0.35 * micro)
                self.log_cause("micro", f"{sp_name} #{cid} micro-motion ({int(micro * 100)}%) → ornament")

            # Herd pulse (3+ mammals moving together)
            if herd_count >= 3 and (now - self._nat_herd_t >= 1.1 + space * 1.4):
                self._nat_herd_t = now
                self.spawn_sparkle(fx_override=cx, fy_override=0.35, accent=0.95)
                self.log_cause("wildlife", f"Herd ({herd_count} animals) → harmonic shimmer")

            # Field Journal high-confidence snapshot
            if self.midi.journal is not None and raw_frame is not None:
                self.midi.journal.maybe_snapshot(raw_frame, spotlight, self.chord_info.get("label", ""), self.S["progression"])
        else:
            # No mammal in frame: release held pad gently after pad_release grace
            if self.pad and self.pad_release_at is None:
                self.pad_release_at = now + self.S["pad_release"]
            self._nat_last_spotlight_id = None

        # 5. Birds (run concurrently even when a mammal is also in view!)
        for bird in birds[:2]:
            bid = bird["id"]
            bx, by = float(bird["cx"]), float(bird["cy"])
            bspd = math.hypot(float(bird["vx"]), float(bird["vy"]))
            b_cool = (0.42 + 0.95 * space) / (react_m * (1.0 + min(2.0, bspd * 2.0)))
            if now - self._nat_last_bird_t.get(bid, 0.0) >= b_cool:
                self._nat_last_bird_t[bid] = now
                if not self.chord_info:
                    self.set_chord(0, fire_pad=False)
                ch_b = self.v.ch_for("sparkle")
                pan = clamp(round(14 + bx * 100), 14, 114)
                self._send_dest(ch_b, "cc:10", pan if self.S["multitrack"] else clamp(pan, 34, 94))
                self._send_dest(ch_b, "cc:73", clamp(round(max(0, 26 - bspd * 22)), 0, 32))
                self._send_dest(ch_b, "cc:94", clamp(round((45 + min(1.0, bspd) * 65) * sp_m), 24, 118))
                self.spawn_sparkle(fx_override=bx, fy_override=min(0.35, by), accent=1.05)
                self._badge("BIRD", 0.55)
                self.log_cause("bird", f"BIRD #{bid} pan {int((bx - 0.5) * 200):+d} → high motif")
                if self.midi.journal is not None and raw_frame is not None:
                    self.midi.journal.maybe_snapshot(raw_frame, bird, self.chord_info.get("label", ""), self.S["progression"])

        # 6. Pure Ecology Fallback (Wind gusts & Water/Leaf ripples when no mammal spotlight is active)
        if spotlight is None:
            w_spd = float(wind.get("speed", 0.0))
            w_coh = float(wind.get("coherence", 0.0))
            w_vx = float(wind.get("vx", 0.0))
            sky_s = strata.get("sky") or {}
            mid_s = strata.get("mid") or {}
            gnd_s = strata.get("ground") or {}

            # Slow cloud/wind filter breath
            cut_eco = clamp(round(base_cut + min(34.0, w_spd * 22.0)), 22, 126)
            for ch in self.v.active_channels():
                self._send_dest(ch, "cc:102", cut_eco)
                self._send_dest(ch, "cc:91", clamp(round((54 + space * 46) * sp_m), 26, 122))

            # Coherent Wind Gust across tall grass / trees
            wind_thresh = 0.28 + 0.35 * space
            wind_cool = (1.6 + 2.2 * space) / react_m
            if w_spd >= wind_thresh and w_coh >= 0.48 and (now - self._nat_last_wind_t >= wind_cool):
                self._nat_last_wind_t = now
                z_idx = clamp(int(((w_vx * 0.35) + 0.5) * self.S["chord_zones"]), 0, self.S["chord_zones"] - 1)
                self.set_chord(z_idx, fire_pad=self.S["pad"])
                self.pad_release_at = now + self.S["pad_release"]
                ch_sp = self.v.ch_for("sparkle")
                pan = clamp(round(64 + max(-48, min(48, w_vx * 36))), 16, 112)
                self._send_dest(ch_sp, "cc:10", pan if self.S["multitrack"] else clamp(pan, 36, 92))
                self._send_dest(ch_sp, "cc:94", clamp(round(78 * sp_m), 24, 116))
                self.spawn_sparkle(fx_override=0.5 + max(-0.4, min(0.4, w_vx * 0.3)), fy_override=0.35, accent=0.9)
                direction = "→R" if w_vx >= 0 else "←L"
                self._badge(f"WIND {direction}", 0.7)
                self.log_cause("wind", f"Wind gust ({int(w_coh * 100)}% {direction}) → {self.chord_info.get('label', '')}")
            else:
                # Localized waterhole ripples / leaf rustles (spacious cooldown!)
                drop_thresh = 0.24 + 0.38 * space
                drop_cool = (0.75 + 2.1 * space) / react_m
                best_band = max(("sky", "mid", "ground"), key=lambda b: float((strata.get(b) or {}).get("energy", 0.0)))
                best_e = float((strata.get(best_band) or {}).get("energy", 0.0))
                if best_e >= drop_thresh and (now - self._nat_last_drop_t >= drop_cool):
                    self._nat_last_drop_t = now
                    st_b = strata[best_band]
                    px, py = float(st_b["peak_x"]), float(st_b["peak_y"])
                    if not self.chord_info:
                        self.set_chord(clamp(int(px * self.S["chord_zones"]), 0, self.S["chord_zones"] - 1), fire_pad=False)
                    ch_sp = self.v.ch_for("sparkle")
                    pan = clamp(round(18 + px * 92), 16, 112)
                    self._send_dest(ch_sp, "cc:10", pan if self.S["multitrack"] else clamp(pan, 36, 92))
                    self.spawn_sparkle(fx_override=px, fy_override=py, accent=0.72 + 0.3 * best_e)
                    self.log_cause("eco", f"{best_band.capitalize()} ripple ({int(best_e * 100)}%) → droplet")

            # Slow background presence (e.g. camouflaged animal even if ML is off!)
            mid_slow = float(mid_s.get("slow", 0.0))
            if mid_slow > 0.42 and not self.pad and self.S["pad"]:
                z_idx = clamp(int(float(mid_s.get("peak_x", 0.5)) * self.S["chord_zones"]), 0, self.S["chord_zones"] - 1)
                self.set_chord(z_idx, fire_pad=True)
                self.pad_release_at = now + self.S["pad_release"]
                self.log_cause("eco", f"Slow silhouette presence → {self.chord_info.get('label', '')}")

    # ---- Seamless live setting updates (NO abrupt panic on scale/root/voicing changes!)
    def setting_changed(self, k: str):
        hard_reset = {"mode", "channel", "multitrack", "ch_drone", "ch_pad", "ch_sparkle", "ch_lead", "ch_perc", "th_slide", "bend_range"}
        revoice = {"scale", "root", "progression", "voicing", "pad_oct", "pad_size", "chord_zones", "harp_strings", "harp_oct", "harp_chord_only", "audio_profile"}
        if k in hard_reset:
            self.panic()
            self.on = False
            self.present = 0
        elif k in revoice:
            # Smoothly voice-lead active harmony into the new scale/progression/voicing!
            if self.S["mode"] in ("ambient", "harp", "arp", "nature"):
                z = max(0, self.zone) if self.zone >= 0 else 0
                pad_on = self.S["pad"] and bool(self.pad)
                self.set_chord(z, fire_pad=pad_on)

    # ---- Live State Telemetry for Control Panel (~30 Hz)
    def state(self) -> dict:
        now = time.monotonic()
        fps = sum(1 for t in self.frames if now - t < 1.0)
        active_v, rel_v = self.v.voice_load(now)
        mode = self.S["mode"]
        zones = self.S["chord_zones"]
        zone_labels = [zone_label(i, self.S["progression"], self.S["scale"], self.S["root"]) for i in range(zones)]
        recent_plucks = [[idx, round(now - t, 3)] for idx, t in self.harp_plucks if now - t < 0.8]

        return {
            "t": "state",
            "phone": now - self.last_frame < 1.0,
            "sim": now - self.last_sim < 0.4,
            "fps": fps,
            "on": self.on,
            "muted": self.muted,
            "x": round(self.fx, 4),
            "y": round(self.fy, 4),
            "z": round(self.z, 3),
            "vx": round(self.vx, 3),
            "vy": round(self.vy, 3),
            "speed": round(self.speed, 3),
            "still": round(self.still_bloom, 3),
            "raw": self.raw,
            "bright": round(self.brightness(), 3) if self.on else 0.0,
            "on2": self.on2,
            "x2": round(self.fx2, 4),
            "y2": round(self.fy2, 4),
            "z2": round(self.z2, 3),
            "notes": sorted([v["note"], v["owner"], v["ch"] + 1] for v in self.v.sounding.values()),
            "voices": active_v,
            "rel_voices": rel_v,
            "max_voices": self.S["max_voices"],
            "chord": [note_name(n) for n in self.chord],
            "chord_label": self.chord_info.get("label", ""),
            "chord_roman": self.chord_info.get("roman", ""),
            "zone": self.zone,
            "zone_labels": zone_labels,
            "lead": note_name(self.lead) if self.lead is not None else "",
            "idx": self.idx,
            "grid": [NAMES[n % 12] for n in self.theremin_notes()] if mode == "theremin" and not self.S["th_slide"] else [],
            "harp_notes": [note_name(n) for n in self.harp_notes] if mode in ("harp", "nature") else [],
            "harp_plucks": recent_plucks,
            "mods": self.live_mods,
            "gesture": self.gesture_badge if now < self.gesture_until else "",
            "bpm": self.S["bpm"],
            "cause_log": list(self.cause_log),
            "vision": self._nat_last_snap if mode == "nature" else None,
        }
