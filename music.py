"""
Light Theremin v3 — Pure Music Theory, Voicings, Progressions, Contour & Motifs.
Zero I/O; fully unit-testable.
"""
import math
import random

NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

SCALES = {
    "lydian": [0, 2, 4, 6, 7, 9, 11],
    "dorian": [0, 2, 3, 5, 7, 9, 10],
    "major": [0, 2, 4, 5, 7, 9, 11],
    "minor": [0, 2, 3, 5, 7, 8, 10],
    "majpent": [0, 2, 4, 7, 9],
    "minpent": [0, 3, 5, 7, 10],
    "mixolydian": [0, 2, 4, 5, 7, 9, 10],
    "phrygian": [0, 1, 3, 5, 7, 8, 10],
    "harmonic_min": [0, 2, 3, 5, 7, 8, 11],
    "blues": [0, 3, 5, 6, 7, 10],
    "hirajoshi": [0, 2, 3, 7, 8],
    "insen": [0, 1, 5, 7, 10],
    "chromatic": list(range(12)),
}

# Left-to-right diatonic chord zone order across the wall: I vi IV ii V iii vii
CHORD_ORDER = [0, 5, 3, 1, 4, 2, 6]

# Curated cinematic progressions.
# Each step: (roman, root_offset_semitones, quality_suffix, core_intervals, color_extensions, scale_hint)
# Intervals are semitones above the chord's root (root_offset_semitones from key root).
PROGRESSIONS = {
    "diatonic": [],  # built dynamically from active scale + voicing
    "lydian_dream": [
        ("Imaj9", 0, "maj9", [0, 4, 7, 11], [14, 18], [0, 2, 4, 6, 7, 9, 11]),
        ("II/I", 2, "add9", [0, 4, 7, 14], [11, 18], [0, 2, 4, 6, 7, 9, 11]),
        ("vi11", 9, "m11", [0, 3, 7, 10], [14, 17], [0, 2, 4, 6, 7, 9, 11]),
        ("Vadd9", 7, "add9", [0, 4, 7, 14], [11, 16], [0, 2, 4, 6, 7, 9, 11]),
        ("IV#11", 5, "maj7#11", [0, 4, 7, 11], [14, 18], [0, 2, 4, 5, 7, 9, 11]),
        ("iii7", 4, "m7", [0, 3, 7, 10], [14, 17], [0, 2, 4, 6, 7, 9, 11]),
        ("VIIm", 11, "m7", [0, 3, 7, 10], [14, 17], [0, 2, 4, 6, 7, 9, 11]),
    ],
    "blade_runner": [
        ("i9", 0, "m9", [0, 3, 7, 10], [14, 17], [0, 2, 3, 5, 7, 8, 10]),
        ("bVII2", 10, "sus2", [0, 2, 7, 12], [14, 19], [0, 2, 3, 5, 7, 8, 10]),
        ("bVI#11", 8, "maj7#11", [0, 4, 7, 11], [14, 18], [0, 2, 3, 5, 7, 8, 10]),
        ("iv9", 5, "m9", [0, 3, 7, 10], [14, 17], [0, 2, 3, 5, 7, 8, 10]),
        ("V7sus4", 7, "7sus4", [0, 5, 7, 10], [14, 17], [0, 2, 3, 5, 7, 8, 10]),
        ("bIII+", 3, "maj9", [0, 4, 7, 11], [14, 16], [0, 2, 3, 5, 7, 8, 10]),
        ("bII#11", 1, "maj7#11", [0, 4, 7, 11], [14, 18], [0, 1, 3, 5, 7, 8, 10]),
    ],
    "ghibli": [
        ("IVmaj7", 5, "maj7", [0, 4, 7, 11], [14, 18], [0, 2, 4, 5, 7, 9, 11]),
        ("V6", 7, "6/9", [0, 4, 7, 9], [14, 16], [0, 2, 4, 5, 7, 9, 11]),
        ("iii7", 4, "m7", [0, 3, 7, 10], [14, 17], [0, 2, 4, 5, 7, 9, 11]),
        ("vi9", 9, "m9", [0, 3, 7, 10], [14, 17], [0, 2, 4, 5, 7, 9, 11]),
        ("ii9", 2, "m9", [0, 3, 7, 10], [14, 17], [0, 2, 4, 5, 7, 9, 11]),
        ("IVm6", 5, "m6", [0, 3, 7, 9], [14, 17], [0, 2, 4, 5, 7, 8, 11]),
        ("Imaj9", 0, "maj9", [0, 4, 7, 11], [14, 16], [0, 2, 4, 5, 7, 9, 11]),
    ],
    "cinematic_dark": [
        ("i9", 0, "m(add9)", [0, 3, 7, 14], [10, 17], [0, 2, 3, 5, 7, 8, 10]),
        ("bVI", 8, "maj7", [0, 4, 7, 11], [14, 18], [0, 2, 3, 5, 7, 8, 10]),
        ("bIII", 3, "add9", [0, 4, 7, 14], [11, 16], [0, 2, 3, 5, 7, 8, 10]),
        ("bVII", 10, "6", [0, 4, 7, 9], [14, 17], [0, 2, 3, 5, 7, 8, 10]),
        ("iv9", 5, "m9", [0, 3, 7, 10], [14, 17], [0, 2, 3, 5, 7, 8, 10]),
        ("v7", 7, "m7", [0, 3, 7, 10], [14, 17], [0, 2, 3, 5, 7, 8, 10]),
        ("i11", 0, "m11", [0, 3, 7, 10], [14, 17], [0, 2, 3, 5, 7, 8, 10]),
    ],
    "japanese_mist": [
        ("i(sus4)", 0, "sus4", [0, 5, 7, 10], [12, 17], [0, 1, 5, 7, 10]),
        ("bII", 1, "maj7#11", [0, 4, 7, 11], [14, 18], [0, 1, 5, 7, 10]),
        ("v(sus4)", 7, "m7sus4", [0, 5, 7, 10], [15, 17], [0, 1, 5, 7, 10]),
        ("bVII", 10, "sus2", [0, 2, 7, 12], [14, 19], [0, 1, 5, 7, 10]),
        ("IVsus2", 5, "sus2", [0, 2, 7, 12], [14, 19], [0, 1, 5, 7, 10]),
        ("bVI", 8, "maj7", [0, 4, 7, 11], [14, 18], [0, 1, 5, 7, 10]),
        ("i(5)", 0, "5", [0, 7, 12, 17], [10, 19], [0, 1, 5, 7, 10]),
    ],
    "neo_soul": [
        ("Imaj9", 0, "maj9", [0, 4, 7, 11], [14, 16], [0, 2, 4, 5, 7, 9, 11]),
        ("iii9", 4, "m9", [0, 3, 7, 10], [14, 17], [0, 2, 4, 5, 7, 9, 11]),
        ("vi11", 9, "m11", [0, 3, 7, 10], [14, 17], [0, 2, 4, 5, 7, 9, 11]),
        ("II9", 2, "9", [0, 4, 7, 10], [14, 18], [0, 2, 4, 6, 7, 9, 11]),
        ("IVmaj9", 5, "maj9", [0, 4, 7, 11], [14, 18], [0, 2, 4, 5, 7, 9, 11]),
        ("bVII9", 10, "9#11", [0, 4, 7, 10], [14, 18], [0, 2, 4, 6, 7, 9, 10]),
        ("V13sus", 7, "13sus4", [0, 5, 7, 10], [14, 21], [0, 2, 4, 5, 7, 9, 11]),
    ],
}

VOICINGS = ["spread", "lush", "quartal", "triad"]


def clamp(v, lo, hi):
    try:
        v = int(v)
    except (TypeError, ValueError):
        v = lo
    return max(lo, min(hi, v))


def note_name(n: int) -> str:
    return NAMES[n % 12] + str(n // 12 - 1)


def deg_note(base: int, scale: list[int], idx: int) -> int:
    L = len(scale)
    return base + 12 * (idx // L) + scale[idx % L]


def nearest_pitch_for_pc(pc: int, target: float, lo: int = 24, hi: int = 108) -> int:
    """Return the MIDI note with pitch class `pc` closest to `target` within [lo, hi]."""
    pc = pc % 12
    best = None
    best_dist = 9999.0
    # Search octaves around target
    base_oct = int(round(target)) // 12
    for octv in range(base_oct - 2, base_oct + 3):
        cand = octv * 12 + pc
        if lo <= cand <= hi:
            d = abs(cand - target)
            if d < best_dist:
                best_dist = d
                best = cand
    if best is not None:
        return best
    # Fallback inside [lo, hi]
    for cand in range(lo, hi + 1):
        if cand % 12 == pc:
            return cand
    return clamp(int(round(target)), lo, hi)


def snap_to_scale(midi_note: int, root: int, scale: list[int], lo: int = 24, hi: int = 108) -> int:
    """Snap any MIDI note to the nearest pitch belonging to `scale` rooted at `root`."""
    pcs = {(root + s) % 12 for s in scale}
    n = clamp(midi_note, lo, hi)
    if (n % 12) in pcs:
        return n
    for delta in range(1, 7):
        if n + delta <= hi and ((n + delta) % 12) in pcs:
            return n + delta
        if n - delta >= lo and ((n - delta) % 12) in pcs:
            return n - delta
    return n


def scale_shimmer_note(note: int, root: int, scale: list[int], chord_pcs: set[int] | None = None,
                       lo: int = 36, hi: int = 108) -> int:
    """
    Transpose a note upward for shimmer reverb echoes while staying 100% in-scale
    (fixing the old +7/+19 chromatic clash bug on diminished 5ths & pentatonic scales).
    """
    target_jump = random.choice((12, 12, 7, 19, 16))
    raw = note + target_jump
    if raw > hi:
        raw = note + 12
    if raw > hi:
        return note
    if target_jump == 12:
        return raw  # octave is always strictly in scale
    snapped = snap_to_scale(raw, root, scale, lo=lo, hi=hi)
    # Prefer chord tones when close
    if chord_pcs and (snapped % 12) not in chord_pcs:
        for d in (1, -1, 2, -2):
            cand = snapped + d
            if lo <= cand <= hi and (cand % 12) in chord_pcs:
                return cand
    return snapped


def _infer_quality(intervals_mod12: set[int]) -> str:
    has_m3 = 3 in intervals_mod12
    has_M3 = 4 in intervals_mod12
    has_5 = 7 in intervals_mod12
    has_d5 = 6 in intervals_mod12
    has_M7 = 11 in intervals_mod12
    has_m7 = 10 in intervals_mod12
    has_9 = 2 in intervals_mod12
    has_4 = 5 in intervals_mod12
    if has_M3:
        if has_M7 and has_9:
            return "maj9"
        if has_M7:
            return "maj7"
        if has_m7 and has_9:
            return "9"
        if has_m7:
            return "7"
        if has_9:
            return "add9"
        return ""
    if has_m3:
        if has_d5 and not has_5:
            return "m7b5" if has_m7 else "dim"
        if has_m7 and has_9:
            return "m9"
        if has_m7 and has_4:
            return "m11"
        if has_m7:
            return "m7"
        if has_9:
            return "m(add9)"
        return "m"
    if has_4 and has_5:
        return "7sus4" if has_m7 else "sus4"
    if has_9 and has_5:
        return "sus2"
    if has_5:
        return "5"
    return "4"


def _voice_lead(target_pcs: list[int], base_midi: int, prev_chord: list[int],
                voicing: str, lo: int = 36, hi: int = 96) -> list[int]:
    """
    Arrange `target_pcs` into a lush, mud-free voicing that voice-leads smoothly
    from `prev_chord`.
    """
    if not target_pcs:
        return []
    # Deduplicate pitch classes preserving priority order (root/3rd/7th/color)
    pcs = []
    for pc in target_pcs:
        p = pc % 12
        if p not in pcs:
            pcs.append(p)

    # Initial spread layout around base_midi
    if prev_chord:
        centre = sum(prev_chord) / len(prev_chord)
        # Keep centre gently tethered to base_midi + 7 so voice-leading never drifts off into extremes
        centre = centre * 0.72 + (base_midi + 7) * 0.28
    else:
        centre = base_midi + 7

    if voicing == "spread":
        # Open drop-2 style spread: wide intervals (5ths/6ths/9ths), super airy on FM synths
        notes = []
        span = 14 if len(pcs) <= 3 else 17
        lo_t = centre - span * 0.5
        for i, pc in enumerate(pcs):
            frac = i / max(1, len(pcs) - 1) if len(pcs) > 1 else 0.5
            target = lo_t + frac * span
            n = nearest_pitch_for_pc(pc, target, lo, hi)
            while n in notes and n + 12 <= hi:
                n += 12
            notes.append(n)
    elif voicing == "quartal":
        # Stack roughly in 4ths/5ths upward from near base_midi
        notes = []
        cursor = max(lo, min(hi - 18, int(round(centre - 6))))
        for pc in pcs:
            n = nearest_pitch_for_pc(pc, cursor, lo, hi)
            if notes and n <= notes[-1] + 2:
                n += 12
            notes.append(clamp(n, lo, hi))
            cursor = n + 5
    else:
        # Lush / triad: minimize motion toward previous chord centre
        notes = []
        for i, pc in enumerate(pcs):
            # Spread voices slightly around centre
            offset = (i - (len(pcs) - 1) / 2.0) * (4.0 if voicing == "lush" else 3.5)
            n = nearest_pitch_for_pc(pc, centre + offset, lo, hi)
            while n in notes and n + 12 <= hi:
                n += 12
            notes.append(n)

    notes = sorted(set(clamp(n, lo, hi) for n in notes))

    # Anti-mud cleanup: avoid minor/major 2nd crunch below E3 (MIDI 52)
    cleaned = []
    for n in notes:
        if cleaned and n < 54 and (n - cleaned[-1]) <= 2 and n + 12 <= hi:
            n += 12
        cleaned.append(n)
    return sorted(set(cleaned))


def zone_label(zone_idx: int, progression: str, scale_name: str, root: int) -> str:
    """Short label for a wall zone (Roman numeral or chord quality)."""
    prog = PROGRESSIONS.get(progression)
    if prog:
        return prog[zone_idx % len(prog)][0]
    sc = SCALES.get(scale_name, SCALES["lydian"])
    roman = ["I", "II", "III", "IV", "V", "VI", "VII"]
    order = [d for d in CHORD_ORDER if d < len(sc)] or [0]
    deg = order[zone_idx % len(order)]
    return roman[deg % len(roman)]


def build_chord(zone_idx: int, root: int, scale_name: str, progression: str,
                voicing: str, pad_oct: int, pad_size: int,
                y_tension: float = 0.4, prev_chord: list[int] | None = None) -> dict:
    """
    Build a rich, voice-led chord object for the given wall zone.
    Returns dict: {notes, bass_pc, chord_pcs, scale_pcs, label, roman}
    """
    prev_chord = prev_chord or []
    base = 12 * (pad_oct + 1) + root
    pad_size = clamp(pad_size, 2, 5)
    prog = PROGRESSIONS.get(progression)

    if prog:
        roman, roff, suffix, core, exts, hint_scale = prog[zone_idx % len(prog)]
        chord_root_pc = (root + roff) % 12
        # Build pitch classes: core tones + upper extensions unlocked by y_tension
        all_iv = list(core)
        if y_tension > 0.45:
            all_iv.extend(exts[:1])
        if y_tension > 0.72 and len(exts) > 1:
            all_iv.extend(exts[1:2])

        # Choose `pad_size` most expressive tones:
        # For 3-voice pads with high tension, keep root + 3rd/sus + 7th/9th color (shell + color)
        if pad_size == 2:
            chosen_iv = [all_iv[0], all_iv[1] if len(all_iv) > 1 else 7]
        elif pad_size == 3:
            if y_tension > 0.55 and len(all_iv) >= 4:
                # Shell + lush extension (drop plain 5th so 3 voices sound like 5!)
                chosen_iv = [all_iv[0], all_iv[1], all_iv[-1]]
            else:
                chosen_iv = all_iv[:3]
        else:
            chosen_iv = all_iv[:pad_size]

        target_pcs = [(chord_root_pc + iv) % 12 for iv in chosen_iv]
        notes = _voice_lead(target_pcs, base, prev_chord, voicing)
        chord_pcs = {(chord_root_pc + iv) % 12 for iv in all_iv}
        scale_pcs = [(root + s) % 12 for s in hint_scale]
        label = f"{NAMES[chord_root_pc]}{suffix}"
        return {
            "notes": notes,
            "bass_pc": chord_root_pc,
            "chord_pcs": chord_pcs,
            "scale_pcs": scale_pcs,
            "scale_iv": hint_scale,
            "label": label,
            "roman": roman,
        }

    # Diatonic mode built cleanly for BOTH 7-note and 5-note (pentatonic/Japanese) scales!
    sc = SCALES.get(scale_name, SCALES["lydian"])
    order = [d for d in CHORD_ORDER if d < len(sc)] or [0]
    deg = order[zone_idx % len(order)]
    chord_root_pc = (root + sc[deg % len(sc)]) % 12

    if voicing == "quartal" or len(sc) <= 5:
        # Stack every 2nd degree on 5-note scales OR quartal 4ths on 7-note scales
        step = 3 if (voicing == "quartal" and len(sc) >= 7) else 2
        degs = [deg + step * i for i in range(pad_size + 1)]
        if y_tension > 0.65 and len(degs) > pad_size:
            chosen_degs = [degs[0], degs[1]] + degs[3:pad_size + 1]
        else:
            chosen_degs = degs[:pad_size]
        raw_notes = [deg_note(base, sc, d) for d in chosen_degs]
        target_pcs = [n % 12 for n in raw_notes]
    else:
        # 7-note diatonic thirds with Y-tension lifting into 7th/9th/11th
        degs = [deg, deg + 2, deg + 4, deg + 6, deg + 8, deg + 10]
        if pad_size == 3 and y_tension > 0.58:
            # Root + 3rd + 7th/9th (skip 5th for lush open sound)
            chosen_degs = [degs[0], degs[1], degs[4 if y_tension > 0.8 else 3]]
        elif pad_size == 4 and y_tension > 0.72:
            chosen_degs = [degs[0], degs[1], degs[3], degs[4]]
        else:
            chosen_degs = degs[:pad_size]
        raw_notes = [deg_note(base, sc, d) for d in chosen_degs]
        target_pcs = [n % 12 for n in raw_notes]

    notes = _voice_lead(target_pcs, base, prev_chord, voicing)
    chord_pcs = set(target_pcs)
    iv_mod12 = {(pc - chord_root_pc) % 12 for pc in chord_pcs}
    suffix = _infer_quality(iv_mod12)
    scale_pcs = [(root + s) % 12 for s in sc]
    roman = zone_label(zone_idx, "diatonic", scale_name, root)
    return {
        "notes": notes,
        "bass_pc": chord_root_pc,
        "chord_pcs": chord_pcs,
        "scale_pcs": scale_pcs,
        "scale_iv": sc,
        "label": f"{NAMES[chord_root_pc]}{suffix}",
        "roman": roman,
    }


def build_harp_strings(n_strings: int, root: int, scale_iv: list[int],
                       chord_pcs: set[int] | None, low_oct: int,
                       chord_only: bool = True) -> list[int]:
    """
    Build `n_strings` ascending MIDI notes across the wall for Light Harp mode.
    When `chord_only` is True, restricts to active chord pitch classes (+ 9th/5th color)
    so sweeping across the wall always sounds like an angelic cinematic harp glissando.
    """
    n_strings = clamp(n_strings, 8, 28)
    base = 12 * (low_oct + 1) + root
    pcs = sorted(chord_pcs) if (chord_only and chord_pcs and len(chord_pcs) >= 3) else sorted({(root + s) % 12 for s in scale_iv})
    # Rotate pcs to start at or just above root
    pcs = sorted(pcs, key=lambda p: (p - root) % 12)
    notes = []
    cur = base
    while len(notes) < n_strings and cur <= 108:
        if (cur % 12) in pcs:
            notes.append(cur)
        cur += 1
    return notes or [base]


def euclidean_pattern(pulses: int, steps: int) -> list[bool]:
    """Bjorklund algorithm for evenly spaced rhythmic pulses (e.g., E(5,16))."""
    steps = max(1, int(steps))
    pulses = max(0, min(steps, int(pulses)))
    if pulses == 0:
        return [False] * steps
    if pulses == steps:
        return [True] * steps
    pattern = []
    counts = []
    remainders = [pulses]
    divisor = steps - pulses
    level = 0
    while True:
        counts.append(divisor // remainders[level])
        remainders.append(divisor % remainders[level])
        divisor = remainders[level]
        level += 1
        if remainders[level] <= 1:
            break
    counts.append(divisor)

    def build(lv):
        if lv == -1:
            pattern.append(False)
        elif lv == -2:
            pattern.append(True)
        else:
            for _ in range(counts[lv]):
                build(lv - 1)
            if remainders[lv] != 0:
                build(lv - 2)

    build(level)
    # Rotate so beat 0 is always a pulse
    if True in pattern:
        first = pattern.index(True)
        pattern = pattern[first:] + pattern[:first]
    return pattern[:steps]


class MelodicBrain:
    """
    Directional contour + Turing-Machine motif generator.
    Replaces random pitch soup with musical phrasing that tracks the torch's vertical movement.
    """

    def __init__(self):
        self.last_note: int | None = None
        self.motif: list[int] = [0, 2, 4, 2, 5, 4, 2, 1]  # scale-degree offsets
        self.motif_len: int = 6
        self.step_idx: int = 0

    def reset(self):
        self.last_note = None
        self.step_idx = 0

    def _pool(self, root: int, scale_iv: list[int], chord_pcs: set[int],
              lo: int, hi: int) -> tuple[list[int], list[int]]:
        scale_set = {(root + s) % 12 for s in scale_iv}
        all_notes = [n for n in range(lo, hi + 1) if (n % 12) in scale_set or (n % 12) in chord_pcs]
        chord_notes = [n for n in all_notes if (n % 12) in chord_pcs]
        return all_notes or [clamp(lo + 12, lo, hi)], chord_notes or all_notes

    def next_note(self, root: int, scale_iv: list[int], chord_pcs: set[int],
                  target_midi: float, vy: float = 0.0, motif_lock: float = 0.35,
                  avoid_notes: set[int] | None = None, lo: int = 48, hi: int = 104) -> int:
        avoid = avoid_notes or set()
        all_notes, chord_notes = self._pool(root, scale_iv, chord_pcs, lo, hi)
        pool = chord_notes if (chord_notes and random.random() < 0.72) else all_notes

        # Turing-Machine motif mode
        if motif_lock > 0.05:
            idx = self.step_idx % self.motif_len
            self.step_idx += 1
            # Slowly mutate motif slots inversely proportional to motif_lock
            mut_prob = (1.0 - motif_lock) * 0.45
            if random.random() < mut_prob:
                self.motif[idx] = clamp(self.motif[idx] + random.choice((-2, -1, 1, 2)), -4, 7)
            deg_off = self.motif[idx]
            # Anchor motif around target_midi
            anchor_idx = min(range(len(pool)), key=lambda i: abs(pool[i] - target_midi))
            pick_idx = clamp(anchor_idx + deg_off // 2, 0, len(pool) - 1)
            cand = pool[pick_idx]
        else:
            # Directional melodic contour
            if self.last_note is None:
                cand = min(pool, key=lambda n: abs(n - target_midi))
            else:
                # Motion bias: vy < 0 means torch moving UP on screen -> higher pitch
                dir_pull = -vy * 4.5 + (target_midi - self.last_note) * 0.32
                ideal = self.last_note + max(-7.0, min(7.0, dir_pull))
                # Score candidates: reward 2nds/3rds/5ths (2..7 semitones), penalize repeats & huge jumps
                scored = []
                for n in pool:
                    jump = abs(n - self.last_note)
                    dist = abs(n - ideal)
                    if jump == 0:
                        w = 0.12
                    elif jump <= 5:
                        w = 2.4 / (1.0 + dist * 0.35)
                    elif jump <= 8:
                        w = 1.6 / (1.0 + dist * 0.35)
                    elif jump == 12:
                        w = 0.8 / (1.0 + dist * 0.3)
                    else:
                        w = 0.15 / (1.0 + dist * 0.5)
                    if (n % 12) in chord_pcs:
                        w *= 1.35
                    scored.append((n, w))
                total = sum(w for _, w in scored)
                r = random.random() * total
                acc = 0.0
                cand = scored[0][0]
                for n, w in scored:
                    acc += w
                    if acc >= r:
                        cand = n
                        break

        # Avoid colliding with currently held drone/pad notes on the same channel!
        if cand in avoid:
            alts = [n for n in pool if n not in avoid]
            if alts:
                cand = min(alts, key=lambda n: abs(n - cand))
            elif cand + 12 <= hi and (cand + 12) not in avoid:
                cand += 12

        self.last_note = cand
        return cand

    def sweep_notes(self, root: int, scale_iv: list[int], chord_pcs: set[int],
                    target_midi: float, ascending: bool = True, count: int = 4,
                    avoid_notes: set[int] | None = None, lo: int = 48, hi: int = 104) -> list[int]:
        """Generate an instant cascading harp sweep for whip/slash gestures."""
        avoid = avoid_notes or set()
        _, chord_notes = self._pool(root, scale_iv, chord_pcs, lo, hi)
        usable = [n for n in chord_notes if n not in avoid] or chord_notes
        if not usable:
            return []
        start_i = min(range(len(usable)), key=lambda i: abs(usable[i] - target_midi))
        out = []
        step = 1 if ascending else -1
        for k in range(count):
            idx = clamp(start_i + k * step, 0, len(usable) - 1)
            n = usable[idx]
            if n not in out:
                out.append(n)
        if out:
            self.last_note = out[-1]
        return out
