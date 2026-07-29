import time
import math
import statistics
import gc
import torch
import sys
from pathlib import Path

# ===== EDIT THESE =====
# Resolved against this file's folder, so the script runs from any directory.
MODEL_PATH = str(Path(__file__).resolve().parent / "best.pt")
INPUT_SHAPE = (1, 3, 640, 640)  # typical YOLO input; adjust if different
WARMUP_ITERS = 3
MEASURE_ITERS = 10
USE_CUDA_IF_AVAILABLE = False   # set True if you want to test GPU
# ======================

def percentile(data, p):
    s = sorted(data)
    k = (len(s)-1) * (p/100)
    f, c = math.floor(k), math.ceil(k)
    if f == c:
        return s[int(k)]
    return s[int(f)] * (c-k) + s[int(c)] * (k-f)

def make_fake_input(shape, device):
    return torch.randn(*shape, device=device)

def load_model(path, device):
    """
    Handles both Ultralytics YOLO checkpoints and plain PyTorch models safely.
    """
    t0 = time.perf_counter()

    # Try Ultralytics first
    try:
        import ultralytics
        print("Attempting to load with Ultralytics...")
        yolo = ultralytics.YOLO(path)
        internal = getattr(yolo, "model", None)
        if internal is None:
            model = yolo  # maybe YOLO object is callable
        else:
            class YOLOWrapper(torch.nn.Module):
                def __init__(self, m): super().__init__(); self.m = m
                def forward(self, x): return self.m(x)
            model = YOLOWrapper(internal)
        model.to(device).eval()
        load_time = time.perf_counter() - t0
        print(f"Loaded Ultralytics model in {load_time:.2f}s")
        return model, load_time
    except Exception as e:
        print(f"Ultralytics load failed, falling back to torch.load: {e}")

    # Fallback: allowlist class + load raw
    try:
        from torch import serialization
        try:
            import ultralytics
            serialization.add_safe_globals([ultralytics.nn.tasks.DetectionModel])
        except Exception:
            pass
        obj = torch.load(path, map_location=device, weights_only=False)
    except Exception as e:
        print("torch.load fallback failed:", e)
        raise RuntimeError("Failed to load model. Ensure you installed ultralytics.") from e

    # Normalize
    if hasattr(obj, "eval") and callable(obj.eval):
        model = obj
    elif isinstance(obj, dict) and "model" in obj and hasattr(obj["model"], "eval"):
        model = obj["model"]
    else:
        print("Unknown checkpoint type; if it's a state_dict, define model class manually.")
        sys.exit(1)

    model.to(device).eval()
    load_time = time.perf_counter() - t0
    print(f"Loaded via torch.load in {load_time:.2f}s")
    return model, load_time

def run_once(model, inp, device):
    if device.type == "cuda": torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        _ = model(inp)
    if device.type == "cuda": torch.cuda.synchronize()
    return time.perf_counter() - t0

def main():
    device = torch.device("cuda" if (USE_CUDA_IF_AVAILABLE and torch.cuda.is_available()) else "cpu")
    print(f"\nUsing device: {device}")

    gc.collect()
    model, load_time = load_model(MODEL_PATH, device)
    print(f"Model load time: {load_time:.3f} s")

    inp = make_fake_input(INPUT_SHAPE, device)

    print(f"\nWarming up {WARMUP_ITERS} runs...")
    for i in range(WARMUP_ITERS):
        t = run_once(model, inp, device)
        print(f" warmup {i+1}/{WARMUP_ITERS}: {t:.4f}s")

    print(f"\nMeasuring {MEASURE_ITERS} runs...")
    times = [run_once(model, inp, device) for _ in range(MEASURE_ITERS)]
    for i, t in enumerate(times, 1):
        print(f" iter {i}: {t:.4f}s")

    mean = statistics.mean(times)
    med = statistics.median(times)
    p95 = percentile(times, 95)
    p99 = percentile(times, 99)

    print("\n=== Results ===")
    print(f"Median: {med:.4f}s")
    print(f"Mean:   {mean:.4f}s")
    print(f"Min:    {min(times):.4f}s")
    print(f"Max:    {max(times):.4f}s")
    print(f"P95:    {p95:.4f}s")
    print(f"P99:    {p99:.4f}s")

if __name__ == "__main__":
    main()
