#!/usr/bin/env python3
"""
Pre-download & cache MegaDetector v6 (and optional yolo11n species crop tagger)
into ./models/ so Nature / Wildlife mode runs 100% offline in a game reserve.
"""
import argparse
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODELS_DIR = HERE / "models"

MODEL_URLS = {
    "c": ("MDV6-yolov10-c.pt", "https://zenodo.org/records/15398270/files/MDV6-yolov10-c.pt?download=1"),
    "e": ("MDV6-yolov10-e.pt", "https://zenodo.org/records/15398270/files/MDV6-yolov10-e.pt?download=1"),
}


def download_file(url: str, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 1_000_000:
        print(f"  [ok] {dst.name} already cached ({dst.stat().st_size / 1e6:.1f} MB)")
        return dst
    tmp = dst.with_suffix(".part")
    print(f"  [..] downloading {dst.name} ...")
    req = urllib.request.Request(url, headers={"User-Agent": "LightTheremin-Wildlife/3.0"})
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        done = 0
        while True:
            chunk = r.read(262_144)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            if total > 0:
                pct = done * 100 // total
                print(f"\r       {done / 1e6:.1f} / {total / 1e6:.1f} MB ({pct}%)", end="", flush=True)
    print()
    tmp.replace(dst)
    print(f"  [ok] saved {dst.name} ({dst.stat().st_size / 1e6:.1f} MB)")
    return dst


def verify_model(path: Path):
    import numpy as np
    import torch
    from ultralytics import YOLO

    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    model = YOLO(str(path))
    dummy = np.zeros((480, 640, 3), dtype=np.uint8)
    res = model.predict(dummy, imgsz=480, device=dev, verbose=False)
    names = getattr(model, "names", {})
    print(f"  [ok] verified {path.name} on {dev.upper()} · classes={names} · boxes={len(res[0].boxes)}")


def main():
    ap = argparse.ArgumentParser(description="Download & verify offline wildlife models for Light Theremin.")
    ap.add_argument("--models", default="c,e", help="Comma-separated MDV6 variants to cache: c, e (default: c,e)")
    ap.add_argument("--species", action="store_true", default=True, help="Also cache tiny yolo11n.pt crop tagger")
    ap.add_argument("--no-species", action="store_false", dest="species")
    args = ap.parse_args()

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    print("Caching offline wildlife models into:", MODELS_DIR)
    for key in [k.strip().lower() for k in args.models.split(",") if k.strip()]:
        if key not in MODEL_URLS:
            print(f"  !! unknown variant '{key}' (use c or e)")
            continue
        fname, url = MODEL_URLS[key]
        p = download_file(url, MODELS_DIR / fname)
        verify_model(p)

    if args.species:
        from ultralytics import YOLO
        sp = MODELS_DIR / "yolo11n.pt"
        if not sp.exists():
            print("  [..] caching yolo11n.pt (5 MB bird/species crop tagger)...")
            m = YOLO("yolo11n.pt")
            src = Path(m.ckpt_path) if getattr(m, "ckpt_path", None) else Path("yolo11n.pt")
            if src.exists() and src.resolve() != sp.resolve():
                sp.write_bytes(src.read_bytes())
                if src.parent == HERE:
                    src.unlink(missing_ok=True)
        if sp.exists():
            verify_model(sp)

    print("\nAll wildlife models cached & verified 100% offline!")


if __name__ == "__main__":
    main()
