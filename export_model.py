#!/usr/bin/env python3
"""Export best.pt to a faster runtime, for CPU-only machines.

    python export_model.py                 # ONNX (works everywhere)
    python export_model.py --format openvino   # usually fastest on Intel CPUs

The exported model is written next to best.pt, and SkyGuard picks it up on the
next start without any further configuration - see InferenceEngine._resolve_weights.
Nothing here is required: the PyTorch model works fine, this is just faster on
machines without a GPU.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

REQUIREMENTS = {
    "onnx": ["onnx", "onnxruntime", "onnxslim"],
    "openvino": ["openvino", "onnx"],
}


def missing(packages):
    import importlib.util

    return [p for p in packages if importlib.util.find_spec(p.replace("-", "_")) is None]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", default=str(BASE_DIR / "best.pt"))
    parser.add_argument("--format", choices=sorted(REQUIREMENTS), default="onnx")
    parser.add_argument("--imgsz", type=int, default=640,
                        help="maximum input size the export supports (default 640)")
    parser.add_argument("--static", action="store_true",
                        help="fix the input size instead of allowing any size up to --imgsz")
    args = parser.parse_args(argv)

    weights = Path(args.weights)
    if not weights.exists():
        print(f"{weights} is missing. Start SkyGuard once and it will download the model.")
        return 1

    absent = missing(REQUIREMENTS[args.format])
    if absent:
        python = Path(sys.executable)
        print(f"The {args.format} export needs packages that are not installed:\n")
        print(f"    {python} -m pip install {' '.join(absent)}\n")
        print("Run that, then try again.")
        return 1

    from ultralytics import YOLO

    print(f"Exporting {weights.name} to {args.format} (this takes a minute) ...")
    model = YOLO(str(weights))
    # Dynamic shapes matter here: SkyGuard changes the input size on the fly to
    # keep the frame rate steady, and a static export would pin it.
    output = model.export(
        format=args.format,
        imgsz=args.imgsz,
        dynamic=not args.static,
        simplify=True,
        half=False,
    )

    produced = Path(output)
    target = weights.with_suffix(".onnx") if args.format == "onnx" else \
        weights.parent / f"{weights.stem}_openvino_model"
    if produced.resolve() != target.resolve():
        if target.exists():
            shutil.rmtree(target) if target.is_dir() else target.unlink()
        shutil.move(str(produced), str(target))

    print(f"\nWritten to {target}")
    print("Restart SkyGuard - it will use this automatically and log which weights it loaded.")
    print("Delete it to go back to the PyTorch model.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
