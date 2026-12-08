#!/usr/bin/env python3
"""
Light Theremin v3 — JIANT FM + Nature/Wildlife CV Edition ("Sonic Binoculars")
  Torch Mode  : iPhone 60fps --Wi-Fi--> Mac engine --USB MIDI--> FM-1 (JIANT FM)
  Nature Mode : iPhone Continuity Cam (USB-C) or Hotspot --CV + MegaDetector v6--> Mac engine --USB MIDI--> FM-1

  Phone page    : https://<mac-ip>:8443   (60fps torch tracker OR Hotspot nature stream)
  Control center: http://localhost:8080   (Live Vision Control Center + cockpit)

Usage:
  bash start.sh                    start everything
  bash start.sh --nature           start directly in Nature / Wildlife CV mode
  bash start.sh --list-cams        list available macOS / Continuity cameras
  bash start.sh --nature --video clip.mp4   replay a wildlife video at home
  bash start.sh --setup-wildlife   install Python 3.12 ML deps & cache offline MegaDetector models
  bash start.sh --test             play a test scale on the FM-1
  bash start.sh --list             list MIDI outputs
  bash start.sh --dry-run          no MIDI, print messages instead
"""
import argparse
import asyncio
import datetime
import ipaddress
import json
import socket
import ssl
import sys
import time
import webbrowser
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from engine import (
    DEFAULT_MODS,
    Engine,
    JIANT_DESTS,
    MOD_SOURCES,
    MOD_TARGETS,
    MidiInRemote,
    MidiOut,
    NATURE_VIBES,
    PHONE_KEYS,
    PRESETS,
    SPEC,
    coerce,
    coerce_mods,
    defaults,
)
from journal import FieldJournal
from vision import NatureVisionPipeline
from vision_input import list_cameras

CERT_DIR = HERE / "certs"
SETTINGS_FILE = HERE / "settings.json"
SETTINGS_VERSION = 3
MIGRATE_KEEP_KEYS = ("thresh", "flip_x", "flip_y", "facing", "channel", "max_voices")


def load_settings() -> dict:
    s = defaults()
    try:
        raw = json.loads(SETTINGS_FILE.read_text())
        if not isinstance(raw, dict):
            return s
        if raw.get("_v", 0) < SETTINGS_VERSION:
            for k in MIGRATE_KEEP_KEYS:
                if k in raw and k in SPEC:
                    s[k] = coerce(k, raw[k])
        else:
            for k, v in raw.items():
                if k in SPEC or k in ("mods", "user_presets"):
                    s[k] = coerce(k, v)
    except (OSError, ValueError):
        pass
    return s


def save_settings(s: dict):
    try:
        payload = {"_v": SETTINGS_VERSION, **s}
        SETTINGS_FILE.write_text(json.dumps(payload, indent=1) + "\n")
    except OSError as e:
        print(f"!! couldn't save settings: {e}")


# ---------------------------------------------------------------- network ---
def local_ip() -> str:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


def ensure_cert(ip: str):
    """Self-signed cert so Safari will allow camera access (needs HTTPS)."""
    CERT_DIR.mkdir(exist_ok=True)
    crt, key, marker = CERT_DIR / "cert.pem", CERT_DIR / "key.pem", CERT_DIR / "ip.txt"
    if crt.exists() and key.exists() and marker.exists() and marker.read_text().strip() == ip:
        return crt, key
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.x509.oid import NameOID

    k = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "light-theremin.local")])
    san = [x509.DNSName("localhost"), x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]
    try:
        san.append(x509.IPAddress(ipaddress.ip_address(ip)))
    except ValueError:
        pass
    now = datetime.datetime.now(datetime.timezone.utc)
    cert = (
        x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(k.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(days=1))
        .not_valid_after(now + datetime.timedelta(days=800))
        .add_extension(x509.SubjectAlternativeName(san), critical=False)
        .sign(k, hashes.SHA256())
    )
    key.write_bytes(
        k.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.TraditionalOpenSSL,
            serialization.NoEncryption(),
        )
    )
    crt.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    marker.write_text(ip)
    return crt, key


def qr_svg(text: str) -> str:
    try:
        import qrcode
        import qrcode.image.svg
        img = qrcode.make(text, image_factory=qrcode.image.svg.SvgPathImage, border=2)
        out = img.to_string()
        return out.decode() if isinstance(out, bytes) else out
    except Exception:
        return ""


def test_scale(midi: MidiOut):
    print(f"Playing a test scale on: {midi.name}")
    for n in [57, 60, 62, 64, 67, 69, 72, 69, 67, 64, 62, 60, 57]:
        midi.note_on(0, n, 100)
        time.sleep(0.20)
        midi.note_off(0, n)
        time.sleep(0.03)
    midi.panic()
    print("Done. If you heard nothing: check FM-1 volume/speaker and JIANT MIDI BASE CH (default 1).")


# ------------------------------------------------------------------ hub -----
class Hub:
    def __init__(self, engine: Engine, S: dict, midi: MidiOut, phone_url: str,
                 video_override: str | None = None):
        self.e, self.S, self.midi, self.phone_url = engine, S, midi, phone_url
        self.video_override = video_override
        self.panels = set()
        self.phones = set()
        self.calib = {"seq": 0, "action": "learn"}
        self.http_phone = False
        self.dirty = False
        self.loop: asyncio.AbstractEventLoop | None = None

        # Field Journal (MIDI + wildlife sighting snapshots)
        self.journal = FieldJournal()
        self.midi.journal = self.journal

        # 3-Layer Wildlife Vision Pipeline (runs only when mode == "nature")
        self.vision = NatureVisionPipeline(
            source=self._effective_vision_source(),
            md_variant=S.get("nature_model", "c"),
            on_update=self._on_vision_thread_update,
        )
        self._sync_vision_params()
        self.cameras_cache: list[dict] = []

        # Bi-directional FM-1 Backpack MIDI Remote
        self.remote: MidiInRemote | None = None

    def _effective_vision_source(self) -> str:
        if self.video_override:
            return f"video:{self.video_override}"
        return self.S.get("nature_cam", "auto")

    def _sync_vision_params(self):
        self.vision.pan_thresh = float(self.S.get("nature_pan_thresh", 1.65))
        self.vision.ml_conf = float(self.S.get("nature_conf", 0.35))
        self.vision.ml_enabled = bool(self.S.get("nature_ml", True))

    def sync_mode_services(self):
        """Start/stop camera & ML threads cleanly as mode changes; sync Field Journal."""
        self._sync_vision_params()
        if self.S["mode"] == "nature":
            self.vision.start(source=self._effective_vision_source(), md_variant=self.S.get("nature_model", "c"))
        else:
            if self.vision.running:
                self.vision.stop()
        if self.S.get("field_journal") and not self.journal.active:
            d = self.journal.start()
            self.e.log_cause("sys", f"Field Journal started → {Path(d).name}")
        elif not self.S.get("field_journal") and self.journal.active:
            res = self.journal.stop()
            if res.get("saved"):
                self.e.log_cause("sys", f"Field Journal saved ({res.get('sightings', 0)} sightings)")

    def _on_vision_thread_update(self, snap: dict, raw_frame):
        """Safe bridge from background OpenCV thread onto the asyncio music loop."""
        if self.loop is not None and not self.loop.is_closed():
            self.loop.call_soon_threadsafe(self.e.nature_update, snap, raw_frame)

    def handle_remote_action(self, action: str):
        """Triggered from FM-1 USB MIDI In thread (Track 6 keys) while Mac is in a backpack."""
        if self.loop is None or self.loop.is_closed():
            return
        self.loop.call_soon_threadsafe(asyncio.create_task, self._run_remote_action(action))

    async def _run_remote_action(self, action: str):
        if action == "mute_toggle":
            self.e.set_muted(not self.e.muted)
        elif action == "cycle_nature_vibe":
            self.e.nature_vibe_idx = (self.e.nature_vibe_idx + 1) % len(NATURE_VIBES)
            vibe = NATURE_VIBES[self.e.nature_vibe_idx]
            await self.handle_panel({"t": "preset", "name": vibe})
            self.e.log_cause("sys", f"FM-1 Remote → {vibe}")
        elif action == "learn_wind":
            self.vision.learn_wind()
            self.e._badge("WIND CALIB", 1.2)
            self.e.log_cause("sys", "FM-1 Remote → Learning ambient wind (4s)")
        elif action == "toggle_audio_profile":
            nxt = "speaker" if self.S["audio_profile"] == "aux" else "aux"
            await self.handle_panel({"t": "set", "k": "audio_profile", "v": nxt})
            self.e._badge(nxt.upper(), 1.0)
            self.e.log_cause("sys", f"FM-1 Remote → Audio profile: {nxt}")

    def phone_cfg(self) -> dict:
        c = {k: self.S[k] for k in PHONE_KEYS}
        c["calib"] = self.calib
        c["mode"] = self.S["mode"]
        return {"t": "cfg", "cfg": c, "port": self.midi.name}

    async def push_phones(self):
        msg = self.phone_cfg()
        for ws in list(self.phones):
            try:
                await ws.send_json(msg)
            except Exception:
                self.phones.discard(ws)

    async def push_panels(self, msg: dict):
        for ws in list(self.panels):
            try:
                await ws.send_json(msg)
            except Exception:
                self.panels.discard(ws)

    def panel_hello(self) -> dict:
        return {
            "t": "hello",
            "s": self.S,
            "spec": {k: [v[0], v[1], v[2]] for k, v in SPEC.items()},
            "presets": list(PRESETS),
            "user_presets": sorted(self.S.get("user_presets", {}).keys()),
            "jiant_dests": JIANT_DESTS,
            "mod_sources": MOD_SOURCES,
            "mod_targets": MOD_TARGETS,
            "port": self.midi.name,
            "port2": self.midi.name2,
            "ports": self.midi.list_ports(),
            "remote_port": self.remote.name if self.remote else "",
            "cameras": self.cameras_cache,
            "video_override": self.video_override or "",
            "journal": self.journal.status(),
            "phone_url": self.phone_url,
            "qr": qr_svg(self.phone_url),
        }

    async def _broadcast_settings(self):
        await self.push_panels({
            "t": "settings",
            "s": self.S,
            "user_presets": sorted(self.S.get("user_presets", {}).keys()),
            "port": self.midi.name,
            "port2": self.midi.name2,
            "ports": self.midi.list_ports(),
            "cameras": self.cameras_cache,
            "journal": self.journal.status(),
        })

    async def handle_panel(self, m: dict):
        t = m.get("t")
        if t == "sim":
            self.e.frame(m, is_sim=True)
            return
        if t == "set" and m.get("k") in SPEC:
            k = m["k"]
            old_v = self.S[k]
            self.S[k] = coerce(k, m.get("v"))
            self.e.setting_changed(k)
            self.dirty = True
            if k in ("mode", "field_journal"):
                self.sync_mode_services()
            elif k == "nature_cam" and self.S["mode"] == "nature":
                self.video_override = None
                self.vision.switch_source(self.S["nature_cam"])
            elif k == "nature_model" and self.S["mode"] == "nature":
                self.vision.switch_model(self.S["nature_model"])
            elif k in ("nature_pan_thresh", "nature_conf", "nature_ml"):
                self._sync_vision_params()
            if k in PHONE_KEYS or k == "mode":
                await self.push_phones()
            if old_v != self.S[k] or k in ("mode", "field_journal"):
                await self._broadcast_settings()
        elif t == "set_heatmap":
            self.vision.want_heatmap = bool(m.get("on"))
        elif t == "learn_wind":
            self.vision.learn_wind()
            self.e._badge("WIND CALIB", 1.2)
            self.e.log_cause("sys", "Learning ambient wind baseline (4s)…")
        elif t == "toggle_mute":
            self.e.set_muted(not self.e.muted)
        elif t == "refresh_cams":
            # Probe local cameras off the main event loop
            self.cameras_cache = await asyncio.to_thread(list_cameras)
            await self._broadcast_settings()
        elif t == "set_mod":
            idx = m.get("idx")
            patch = m.get("mod")
            if isinstance(idx, int) and 0 <= idx < 6 and isinstance(patch, dict):
                mods = coerce_mods(self.S.get("mods", DEFAULT_MODS))
                mods[idx].update(patch)
                self.S["mods"] = coerce_mods(mods)
                self.dirty = True
                await self._broadcast_settings()
        elif t == "reset_mods":
            self.S["mods"] = coerce_mods(DEFAULT_MODS)
            self.dirty = True
            await self._broadcast_settings()
        elif t == "sweep_mod":
            idx = m.get("idx")
            if isinstance(idx, int):
                self.e.trigger_cc_sweep(idx)
        elif t == "tap":
            self.e.tap_tempo()
            self.dirty = True
            await self._broadcast_settings()
        elif t == "preset":
            name = m.get("name")
            src = PRESETS.get(name) or self.S.get("user_presets", {}).get(name)
            if isinstance(src, dict):
                old_mode = self.S["mode"]
                old_mt = self.S["multitrack"]
                for k, v in src.items():
                    if k in SPEC or k == "mods":
                        self.S[k] = coerce(k, v)
                if self.S["mode"] != old_mode or self.S["multitrack"] != old_mt:
                    self.e.panic()
                else:
                    self.e.setting_changed("progression")
                self.sync_mode_services()
                self.dirty = True
                await self.push_phones()
                await self._broadcast_settings()
        elif t == "save_preset":
            name = str(m.get("name", "")).strip()[:28]
            if name and name not in PRESETS:
                snap = {k: self.S[k] for k in SPEC if k not in PHONE_KEYS}
                snap["mods"] = coerce_mods(self.S.get("mods"))
                up = dict(self.S.get("user_presets", {}))
                up[name] = snap
                self.S["user_presets"] = up
                self.dirty = True
                await self._broadcast_settings()
        elif t == "del_preset":
            name = str(m.get("name", "")).strip()
            up = dict(self.S.get("user_presets", {}))
            if name in up:
                del up[name]
                self.S["user_presets"] = up
                self.dirty = True
                await self._broadcast_settings()
        elif t == "midi_port":
            port_name = str(m.get("name", ""))
            if m.get("secondary"):
                self.midi.set_secondary_port(port_name)
            else:
                self.e.panic()
                self.midi.switch_port(port_name)
            await self._broadcast_settings()
        elif t == "refresh_ports":
            await self._broadcast_settings()
        elif t == "panic":
            self.e.panic()
        elif t == "calib":
            act = m.get("action")
            if act not in ("learn", "clear", "clear_masks"):
                act = "learn"
            self.calib = {"seq": self.calib["seq"] + 1, "action": act}
            await self.push_phones()

    async def loops(self):
        self.loop = asyncio.get_running_loop()
        last = time.monotonic()
        last_ui = last
        last_save = last
        while True:
            await asyncio.sleep(0.002)
            now = time.monotonic()
            self.e.tick(now - last)
            last = now
            if self.panels and (now - last_ui >= 0.036):  # ~28 Hz Control Center telemetry
                last_ui = now
                st = self.e.state()
                st["journal"] = self.journal.status()
                await self.push_panels(st)
            if self.dirty and (now - last_save >= 0.8):
                last_save = now
                save_settings(self.S)
                self.dirty = False


# ----------------------------------------------------------------- web ------
def build_apps(hub: Hub):
    from aiohttp import WSMsgType, web

    async def phone_page(request):
        return web.FileResponse(HERE / "index.html", headers={"Cache-Control": "no-store"})

    async def panel_page(request):
        return web.FileResponse(HERE / "panel.html", headers={"Cache-Control": "no-store"})

    def handle_phone_msgs(data):
        batch = data if isinstance(data, list) else [data]
        for m in batch:
            if isinstance(m, dict) and m.get("t") == "light":
                hub.e.frame(m, is_sim=False)

    async def phone_ws(request):
        ws = web.WebSocketResponse(heartbeat=10, max_msg_size=2 * 1024 * 1024)
        await ws.prepare(request)
        hub.phones.add(ws)
        print(f"Phone connected ({request.remote})")
        await ws.send_json(hub.phone_cfg())
        try:
            async for msg in ws:
                if msg.type == WSMsgType.BINARY:
                    hub.vision.push_phone_jpeg(msg.data)
                    continue
                if msg.type != WSMsgType.TEXT:
                    continue
                try:
                    data = json.loads(msg.data)
                except ValueError:
                    continue
                if isinstance(data, dict) and data.get("t") == "ping":
                    await ws.send_json({"t": "pong"})
                    continue
                handle_phone_msgs(data)
        finally:
            hub.phones.discard(ws)
            print(f"Phone disconnected ({request.remote})")
        return ws

    async def phone_http(request):
        try:
            data = await request.json()
        except Exception:
            data = []
        if not hub.http_phone:
            print(f"Phone connected over HTTPS fallback ({request.remote})")
            hub.http_phone = True
        handle_phone_msgs(data)
        return web.json_response(hub.phone_cfg())

    async def phone_frame(request):
        data = await request.read()
        if data:
            hub.vision.push_phone_jpeg(data)
        return web.json_response(hub.phone_cfg())

    async def panel_ws(request):
        ws = web.WebSocketResponse(heartbeat=10)
        await ws.prepare(request)
        hub.panels.add(ws)
        await ws.send_json(hub.panel_hello())
        try:
            async for msg in ws:
                if msg.type != WSMsgType.TEXT:
                    continue
                try:
                    await hub.handle_panel(json.loads(msg.data))
                except ValueError:
                    pass
        finally:
            hub.panels.discard(ws)
        return ws

    async def panel_video(request):
        """Live on-demand MJPEG viewfinder stream (0% CPU encoding when no tab is open!)."""
        resp = web.StreamResponse(
            status=200,
            reason="OK",
            headers={
                "Content-Type": "multipart/x-mixed-replace; boundary=frame",
                "Cache-Control": "no-store, no-cache",
            },
        )
        await resp.prepare(request)
        hub.vision.mjpeg_watchers += 1
        last_seq = -1
        try:
            while True:
                jpg, seq = hub.vision.latest_jpeg()
                if jpg and seq != last_seq:
                    last_seq = seq
                    await resp.write(
                        b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                        + str(len(jpg)).encode()
                        + b"\r\n\r\n"
                        + jpg
                        + b"\r\n"
                    )
                await asyncio.sleep(0.05)
        except (asyncio.CancelledError, ConnectionResetError, BrokenPipeError):
            pass
        finally:
            hub.vision.mjpeg_watchers = max(0, hub.vision.mjpeg_watchers - 1)
        return resp

    phone = web.Application()
    phone.router.add_get("/", phone_page)
    phone.router.add_get("/ws", phone_ws)
    phone.router.add_post("/msg", phone_http)
    phone.router.add_post("/frame", phone_frame)

    panel = web.Application()
    panel.router.add_get("/", panel_page)
    panel.router.add_get("/ws", panel_ws)
    panel.router.add_get("/video", panel_video)
    return phone, panel


async def serve(args, midi: MidiOut):
    from aiohttp import web

    ip = local_ip()
    crt, key = ensure_cert(ip)
    ctx = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)
    ctx.load_cert_chain(crt, key)
    phone_url = f"https://{ip}:{args.http_port}"
    panel_url = f"http://localhost:{args.panel_port}"

    S = load_settings()
    if args.nature:
        S["mode"] = "nature"
    if args.camera:
        S["nature_cam"] = args.camera if args.camera in ("auto", "phone") else (f"cam:{args.camera}" if args.camera.isdigit() else args.camera)
    if args.md_model:
        S["nature_model"] = args.md_model
    if args.journal:
        S["field_journal"] = True

    engine = Engine(midi, S)
    hub = Hub(engine, S, midi, phone_url, video_override=args.video)
    hub.remote = MidiInRemote(S, hub.handle_remote_action, port_hint=args.port, dry=args.dry_run)
    phone_app, panel_app = build_apps(hub)

    r1 = web.AppRunner(phone_app)
    await r1.setup()
    await web.TCPSite(r1, "0.0.0.0", args.http_port, ssl_context=ctx).start()
    r2 = web.AppRunner(panel_app)
    await r2.setup()
    await web.TCPSite(r2, "127.0.0.1", args.panel_port).start()

    # Probe local cameras asynchronously if entering Nature mode
    if S["mode"] == "nature":
        hub.cameras_cache = await asyncio.to_thread(list_cameras)
    hub.sync_mode_services()

    print()
    print("=" * 64)
    print("  LIGHT THEREMIN v3 · JIANT FM + Wildlife CV Control Center")
    print(f"  MIDI out       : {midi.name}")
    if hub.remote and hub.remote.name:
        print(f"  FM-1 Remote In : {hub.remote.name}  (Track {S['fm1_remote_ch']}: C=Mute D=Vibe E=Wind F=Spk/Aux)")
    print(f"  Control center : {panel_url}   (on this Mac)")
    print(f"  Phone page     : {phone_url}")
    if S["mode"] == "nature":
        print(f"  Nature CV      : ACTIVE · source={hub._effective_vision_source()} · model=MDV6-{S['nature_model']}")
        print("  Backpack tip   : sudo pmset -b disablesleep 1  (set back to 0 after walk!)")
    print("  Stop with Ctrl+C")
    print("=" * 64)
    try:
        import qrcode
        q = qrcode.QRCode(border=1)
        q.add_data(phone_url)
        q.print_ascii(invert=True)
    except Exception:
        pass
    if not args.no_browser:
        try:
            webbrowser.open(panel_url)
        except Exception:
            pass
    try:
        await hub.loops()
    finally:
        hub.vision.stop()
        if hub.remote:
            hub.remote.close()
        if hub.journal.active:
            res = hub.journal.stop()
            if res.get("midi"):
                print(f"Field Journal saved: {res['midi']} ({res['sightings']} sightings)")
        engine.panic()
        save_settings(S)


def main():
    ap = argparse.ArgumentParser(description="Light Theremin v3: Torch + Nature/Wildlife CV -> JIANT FM")
    ap.add_argument("--list", action="store_true", help="list MIDI outputs and exit")
    ap.add_argument("--list-cams", action="store_true", help="list macOS / Continuity cameras and exit")
    ap.add_argument("--port", help="MIDI output to use (part of its name)")
    ap.add_argument("--test", action="store_true", help="play a test scale and exit")
    ap.add_argument("--nature", action="store_true", help="start directly in Nature / Wildlife CV mode")
    ap.add_argument("--camera", help="Nature camera source: auto | phone | 0 | 1 | cam:0 | cam:1")
    ap.add_argument("--video", help="Replay a local video file in Nature mode (for tuning at home)")
    ap.add_argument("--md-model", choices=["c", "e"], help="MegaDetector v6 variant: c (2.3M fast) or e (29.5M high-recall)")
    ap.add_argument("--journal", action="store_true", help="record MIDI soundtrack & wildlife sighting snapshots")
    ap.add_argument("--dry-run", action="store_true", help="no MIDI; print messages instead")
    ap.add_argument("--verbose", action="store_true", help="print every MIDI message")
    ap.add_argument("--quiet", action="store_true", help="with --dry-run, don't print MIDI")
    ap.add_argument("--no-browser", action="store_true", help="don't open the control center automatically")
    ap.add_argument("--http-port", type=int, default=8443, help="phone page port (default 8443)")
    ap.add_argument("--panel-port", type=int, default=8080, help="control center port (default 8080)")
    args = ap.parse_args()

    if args.list:
        import mido
        names = mido.get_output_names()
        print("MIDI outputs:" if names else "No MIDI outputs found.")
        for n in names:
            print("  -", n)
        return

    if args.list_cams:
        cams = list_cameras()
        print("Available cameras:" if cams else "No cameras detected (check macOS Camera privacy permission).")
        for c in cams:
            print(f"  - {c['id']}  {c['label']}")
        return

    midi = MidiOut(args.port, dry=args.dry_run, verbose=args.verbose and not args.quiet)
    if args.dry_run and args.quiet:
        midi.verbose = False
    if args.test:
        test_scale(midi)
        return
    try:
        asyncio.run(serve(args, midi))
    except KeyboardInterrupt:
        try:
            midi.panic()
        except Exception:
            pass
        print("\nStopped. All notes off.")


if __name__ == "__main__":
    main()
