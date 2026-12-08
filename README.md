# Light Theremin v3 — JIANT FM + Wildlife CV Edition 🔦🌿🎹

Play **JIANT FM** (on the M-VAVE FM-1) with either a **torch on a wall** OR **nature & wildlife moving in a game reserve** ("Sonic Binoculars").

```
Torch Mode  : iPhone 60fps --Wi-Fi--> Mac engine --USB MIDI + Clock--> FM-1 (JIANT FM)
Nature Mode : iPhone Continuity Cam (USB-C) --CV + MegaDetector v6--> Mac engine --USB MIDI--> FM-1
```

## Quick Start
```bash
cd ~/Downloads/light-theremin
bash start.sh                    # Start in default mode (opens Control Center at localhost:8080)
bash start.sh --nature           # Jump straight into Nature / Wildlife CV mode
bash start.sh --setup-wildlife   # One-time: install Python 3.12 ML deps & cache offline MegaDetector v6
bash start.sh --list-cams        # List macOS / iPhone Continuity Cameras
bash start.sh --nature --video clip.mp4   # Replay a local wildlife video to tune at home
```

## Five Expressive Modes
1. **Ambient++**: Curated cinematic chord progressions (*Lydian Dream*, *Blade Runner Noir*, *Ghibli*, *Cinematic Dark*, *Japanese Mist*, *Neo-Soul*), 3+1 spread voicings, chord-following bass, deterministic move-to-pluck melodic contour + Turing motifs, whip harp sweeps, and flash accents.
2. **Light Harp**: 8–24 glowing invisible strings across the wall locked to the active chord.
3. **Groove Arp / Pulse**: Tempo-locked Euclidean & arp cascades + 24 PPQN MIDI Clock to JIANT FM + optional Track 5 `DRUM-X` percussion.
4. **Theremin++**: Fretless scale-magnet glide, dynamic `CC 5` Glide, hand-wiggle pitch-bend vibrato, stillness Aftertouch bloom, and Y-axis harmony duet.
5. **🌿 Nature CV ("Sonic Binoculars")**:
   - **Offline MegaDetector v6** (`MDV6-yolov10-c` 2.3M fast/cool + `MDV6-yolov10-e` 29.5M high-recall + tiny `yolo11n` species crop tagger) running on Apple Silicon MPS — spots camouflaged bush animals (`giraffe`, `zebra`, `elephant`, `bird`, general wildlife) while **masking out walking companions (`person`) & `vehicle` from both ML and motion layers**.
   - **Automatic Pan-Guard + Auto-Settle**: Swinging the phone to aim at a new spot pauses triggers and holds softly into Reverb; settling silently resets the scene baseline and cancels hand tremor.
   - **In-Box Micro-Motion**: Even when a giraffe or antelope stands frozen staring at you, its presence breathes via Aftertouch (`AT`), and ear flicks / chewing / steps inside its box trigger delicate resonant ornaments.
   - **Pure Ecology & Canopy Harp**: When no animals are in view, coherent wind gusts sweep filter & pan in the exact wind direction, water/leaf ripples trigger sparse droplets, and **Canopy Harp** turns overhead trees into a 16-string player piano as you walk.
   - **Live Vision Control Center**: Open `http://localhost:8080` on your Mac to inspect live toggleable CV layers (MegaDetector boxes, 12×9 wind optical flow, fast/slow Dual-Timescale diff heatmap, strata/chords, Creature Radar, Wind Compass, Bush Color Swatch, ML latency, and "Why Did That Note Play?" feed). Drops to **0% video-encoding CPU** when the browser tab is closed in your backpack.

## Game Reserve Backpack Rig (M2 Air + Zero Cell Signal)
1. **Plug in (zero dongles)**: USB-C Port 1 → **iPhone** (Continuity Camera — locked screen, stays charged, zero Wi-Fi/cell needed); USB-C Port 2 → **FM-1** (USB MIDI + stays charged); FM-1 3.5 mm jack → **Aux speaker or open headphones** (or switch **Audio output voicing** to **FM-1 Pocket Speaker**!).
2. **Keep M2 Air awake with lid closed**:
   ```bash
   sudo pmset -b disablesleep 1   # before zipping into backpack
   sudo pmset -b disablesleep 0   # IMPORTANT: run after your walk!
   ```
3. **FM-1 Backpack Remote (no need to open laptop!)**: Select **Track 6** on JIANT FM and tap:
   - **C**: Mute / Resume audio
   - **D**: Cycle Nature Vibe (*Savanna Gold* → *Waterhole Mist* → *Canopy Harp* → *Bush Nocturne*)
   - **E**: Learn Ambient Wind baseline (4 s)
   - **F**: Toggle *FM-1 Pocket Speaker* vs *Aux / Headphones*
4. **Field Journal** (`--journal` or toggle in panel): saves `soundtrack.mid` + high-confidence wildlife snapshots into `./journals/walk_YYYYMMDD_HHMMSS/`.

## JIANT FM Native Integration
Built around JIANT FM's **8 shared voices across 6 tracks** (`Ch 1–6`): uses JIANT's onboard Reverb (`CC 91`), tempo-synced Delay (`CC 94`), Chorus (`CC 93`), Post-Filter (`CC 102`), Engine Cutoff (`CC 74`), Dynamic Attack (`CC 73`), Stereo Pan (`CC 10`), Drive (`CC 104`), Engine Knob `E1` (`CC 16`), and Aftertouch (`AT`). Works out of the box on Track 1 (`Ch 1`), with a 1-click **JIANT Multi-Track (Ch 1–5)** toggle in the Output card.

## Shortcuts (Control Center)
`1–9` Switch presets · `Space` Tap Tempo · `M` Mute / Resume · `Esc` Panic / Stop All
