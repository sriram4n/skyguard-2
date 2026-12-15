"""The detector: one model, one worker thread, an input size that adapts.

Everything expensive happens here, so this is where the low-end-device work
lives:

* the model is loaded, fused and warmed up once, before the first frame;
* every prediction runs on a single shared worker thread, so two video sources
  cannot fight each other for cores and make both of them slow;
* the input size follows the measured latency, so a slow laptop quietly drops to
  192px and keeps a steady frame rate instead of stuttering at 640;
* a short calibration at startup measures this machine and sets the ceiling.
"""

from __future__ import annotations

import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from .config import SIZE_LADDER
from .geometry import Detection
from .logs import get_logger

log = get_logger("engine")


@dataclass
class InferResult:
    detections: List[Detection]
    imgsz: int
    latency_ms: float
    kind: str = "base"
    queued_ms: float = 0.0

    @property
    def best_conf(self) -> float:
        return max((d.conf for d in self.detections), default=0.0)


class AdaptiveSizer:
    """Keeps inference inside a latency budget by moving along the size ladder.

    Sizing up is deliberately more reluctant than sizing down (three good
    observations to grow, one bad run to shrink): a dropped frame is far more
    visible than a slightly coarser detection.
    """

    def __init__(self, start: int, low: int, high: int) -> None:
        self.ladder = [s for s in SIZE_LADDER if low <= s <= high] or [start]
        self.index = self._nearest(start)
        self.ema_ms: Optional[float] = None
        self.measured: Dict[int, float] = {}
        self._good_runs = 0
        self._changed_at = 0.0

    def _nearest(self, size: int) -> int:
        return min(range(len(self.ladder)), key=lambda i: abs(self.ladder[i] - size))

    @property
    def size(self) -> int:
        return self.ladder[self.index]

    def set_bounds(self, low: int, high: int, current: int) -> None:
        ladder = [s for s in SIZE_LADDER if low <= s <= high]
        if ladder and ladder != self.ladder:
            self.ladder = ladder
            self.index = self._nearest(current)

    def observe(self, latency_ms: float, budget_ms: float) -> Optional[int]:
        """Feed in one measurement; returns the new size if it changed."""
        self.ema_ms = latency_ms if self.ema_ms is None else 0.7 * self.ema_ms + 0.3 * latency_ms
        size = self.size
        self.measured[size] = (
            latency_ms if size not in self.measured else 0.8 * self.measured[size] + 0.2 * latency_ms
        )
        now = time.monotonic()
        if now - self._changed_at < 1.0:      # let a change settle before judging it
            return None

        if self.ema_ms > budget_ms * 1.15 and self.index > 0:
            self.index -= 1
            return self._commit(now)

        if self.ema_ms < budget_ms * 0.62 and self.index < len(self.ladder) - 1:
            nxt = self.ladder[self.index + 1]
            # Cost roughly follows area; refuse a step that will obviously bust
            # the budget, using a real measurement when we have one.
            predicted = self.measured.get(nxt, self.ema_ms * (nxt / self.size) ** 2)
            if predicted > budget_ms * 0.95:
                self._good_runs = 0
                return None
            self._good_runs += 1
            if self._good_runs >= 3:
                self.index += 1
                return self._commit(now)
        else:
            self._good_runs = 0
        return None

    def _commit(self, now: float) -> int:
        self._changed_at = now
        self._good_runs = 0
        self.ema_ms = self.measured.get(self.size)
        return self.size


class InferenceEngine:
    def __init__(self, model_path: Path, device: str = "", weights_override: str = "") -> None:
        self.model_path = self._resolve_weights(Path(model_path), weights_override)
        self.device = device or _auto_device()
        self.half = self.device.startswith("cuda")
        self.names: Dict[int, str] = {0: "drone"}
        self.backend = self.model_path.suffix.lstrip(".") or "pt"
        self.ready = False
        self.state = "starting"     # starting | loading | warming | measuring | ready | failed
        self.load_seconds = 0.0
        self.calibration: Dict[int, float] = {}
        # Largest input size this machine can actually afford, measured at
        # startup. Kept here rather than written into the user's settings so a
        # slow laptop cannot permanently cap a fast one.
        self.size_ceiling = 0

        self._model = None
        self._lock = threading.Lock()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="skyguard-infer")
        self._pending = 0
        self._pending_lock = threading.Lock()
        self.total_inferences = 0
        self.total_latency_ms = 0.0

    # -- setup -----------------------------------------------------------
    @staticmethod
    def _resolve_weights(default: Path, override: str) -> Path:
        if override:
            return Path(override)
        # An exported ONNX/OpenVINO model next to best.pt is usually much faster
        # on a CPU-only machine, so prefer it when someone has made one.
        for candidate in (default.with_suffix(".onnx"), default.parent / f"{default.stem}_openvino_model"):
            if candidate.exists():
                return candidate
        return default

    def load(self) -> None:
        if self.ready:
            return
        if not self.model_path.exists():
            raise FileNotFoundError(self.model_path)

        _tune_threads()
        self.state = "loading"
        started = time.perf_counter()
        from ultralytics import YOLO  # imported late: it is slow and noisy

        log.info("loading %s on %s", self.model_path.name, self.device)
        model = YOLO(str(self.model_path))
        try:
            model.to(self.device)
        except Exception as exc:                       # CPU fallback, not fatal
            log.warning("could not move the model to %s (%s), staying on CPU", self.device, exc)
            self.device, self.half = "cpu", False
        try:
            if hasattr(model, "fuse") and self.backend == "pt":
                model.fuse()
        except Exception:
            pass

        self._model = model
        self.names = dict(getattr(model, "names", None) or {0: "drone"})
        self.load_seconds = time.perf_counter() - started
        self.ready = True
        log.info("model ready in %.1fs (classes: %s)", self.load_seconds, ", ".join(self.names.values()))

    def warmup(self, sizes: Sequence[int] = (224, 320)) -> None:
        """First inference on a fresh model is several times slower - spend that
        cost before a real frame arrives."""
        self.state = "warming"
        blank = _calibration_frame()
        for size in sizes:
            try:
                self._locked_predict(blank, size)
            except Exception as exc:
                log.debug("warmup at %d failed: %s", size, exc)
        log.info("warmed up")

    def _locked_predict(self, image: np.ndarray, imgsz: int):
        """Startup work takes the same lock as real inference.

        Without it, calibration and the first real frames run at the same time,
        each with a full set of threads, and both come out several times slower
        than they should - which then teaches the sizer the wrong lesson.
        """
        with self._lock:
            return self._predict(image, imgsz, 0.5, 0.5, 10)

    def calibrate(self, sizes: Sequence[int] = (192, 256, 320, 448), budget_ms: float = 0.0) -> Dict[int, float]:
        """Time this machine so the size ceiling matches what it can actually do."""
        self.state = "measuring"
        frame = _calibration_frame()
        results: Dict[int, float] = {}
        for size in sizes:
            try:
                samples = []
                for _ in range(2):
                    started = time.perf_counter()
                    self._locked_predict(frame, size)
                    samples.append((time.perf_counter() - started) * 1000)
                results[size] = min(samples)
            except Exception as exc:
                log.debug("calibration at %d failed: %s", size, exc)
                break
        self.calibration = results
        if results:
            log.info(
                "calibration: %s",
                "  ".join(f"{size}px {ms:.0f}ms" for size, ms in sorted(results.items())),
            )
        return results

    def suggested_max_size(self, budget_ms: float, fallback: int) -> int:
        """Largest calibrated size that still fits the budget (with headroom)."""
        affordable = [size for size, ms in self.calibration.items() if ms <= budget_ms * 0.9]
        if not affordable:
            return min(self.calibration) if self.calibration else fallback
        return max(affordable)

    # -- inference -------------------------------------------------------
    def _predict(self, image: np.ndarray, imgsz: int, conf: float, iou: float, max_det: int):
        # `half` is only passed when it is actually wanted: recent ultralytics
        # prints a deprecation warning for the argument on *every* call, which
        # is both log noise and per-frame overhead.
        extra = {"half": True} if self.half else {}
        return self._model.predict(
            source=image,
            imgsz=int(imgsz),
            conf=float(conf),
            iou=float(iou),
            max_det=int(max_det),
            device=self.device,
            verbose=False,
            augment=False,
            **extra,
        )

    def infer_sync(
        self,
        image: np.ndarray,
        *,
        imgsz: int,
        conf: float,
        iou: float = 0.5,
        max_det: int = 20,
        kind: str = "base",
        zoom_factor: float = 1.0,
    ) -> InferResult:
        if not self.ready:
            raise RuntimeError("the model is not loaded yet")
        started = time.perf_counter()
        with self._lock:  # ultralytics models are not re-entrant
            results = self._predict(image, imgsz, conf, iou, max_det)
        latency_ms = (time.perf_counter() - started) * 1000.0

        detections: List[Detection] = []
        result = results[0] if isinstance(results, (list, tuple)) else results
        boxes = getattr(result, "boxes", None)
        if boxes is not None and len(boxes):
            # One transfer for the whole batch beats one per box by a mile.
            data = boxes.data
            data = data.cpu().numpy() if hasattr(data, "cpu") else np.asarray(data)
            for row in data:
                detections.append(
                    Detection(
                        x1=float(row[0]), y1=float(row[1]),
                        x2=float(row[2]), y2=float(row[3]),
                        conf=float(row[4]), cls=int(row[5]) if len(row) > 5 else 0,
                        origin=kind, zoom_factor=zoom_factor,
                    )
                )

        self.total_inferences += 1
        self.total_latency_ms += latency_ms
        return InferResult(detections=detections, imgsz=int(imgsz), latency_ms=latency_ms, kind=kind)

    async def infer(self, image: np.ndarray, **kwargs) -> InferResult:
        """Run one prediction on the shared worker thread."""
        import asyncio

        queued_at = time.perf_counter()
        with self._pending_lock:
            self._pending += 1
        try:
            loop = asyncio.get_running_loop()
            result = await loop.run_in_executor(
                self._executor, lambda: self.infer_sync(image, **kwargs)
            )
        finally:
            with self._pending_lock:
                self._pending -= 1
        result.queued_ms = (time.perf_counter() - queued_at) * 1000.0 - result.latency_ms
        return result

    @property
    def pending(self) -> int:
        with self._pending_lock:
            return self._pending

    @property
    def busy(self) -> bool:
        return self.pending > 0

    def info(self) -> Dict[str, object]:
        average = self.total_latency_ms / self.total_inferences if self.total_inferences else 0.0
        return {
            "weights": self.model_path.name,
            "backend": self.backend,
            "device": self.device,
            "half": self.half,
            "classes": self.names,
            "ready": self.ready,
            "state": self.state,
            "load_seconds": round(self.load_seconds, 2),
            "inferences": self.total_inferences,
            "avg_latency_ms": round(average, 1),
            "calibration": {str(k): round(v, 1) for k, v in sorted(self.calibration.items())},
            "size_ceiling": self.size_ceiling,
            "threads": _thread_count(),
        }

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)


def _calibration_frame() -> np.ndarray:
    """A sky-like frame to time against.

    Random noise would be simpler, but it makes the network emit a flood of
    candidate boxes and the time then goes into non-maximum suppression rather
    than the convolutions - which reads as "this machine is twice as slow as it
    is" and caps the input size far too low. A smooth gradient with a couple of
    small dark shapes behaves like the real thing.
    """
    height, width = 360, 640
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    column = np.linspace(90, 190, height, dtype=np.uint8).reshape(height, 1)
    frame[:, :, 0] = column + 30
    frame[:, :, 1] = column + 12
    frame[:, :, 2] = column
    for cx, cy, r in ((180, 140, 6), (420, 210, 9), (300, 90, 4)):
        frame[max(cy - r, 0):cy + r, max(cx - r, 0):cx + r] = 45
    return frame


def _auto_device() -> str:
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


def _physical_cores() -> int:
    try:
        import psutil

        cores = psutil.cpu_count(logical=False)
        if cores:
            return int(cores)
    except Exception:
        pass
    return max(1, (os.cpu_count() or 2))


def _tune_threads() -> None:
    """Hyper-threads rarely help convolutions and often hurt; cap at the real
    core count, and leave one core for capture, encoding and the web server."""
    try:
        import torch

        if torch.cuda.is_available():
            return
        cores = _physical_cores()
        threads = max(1, min(cores - 1, 8)) if cores > 2 else max(1, cores)
        torch.set_num_threads(threads)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass  # already started, harmless
        torch.set_flush_denormal(True)
        log.info("using %d inference threads (%d physical cores)", threads, cores)
    except Exception as exc:
        log.debug("thread tuning skipped: %s", exc)


def _thread_count() -> int:
    try:
        import torch

        return int(torch.get_num_threads())
    except Exception:
        return 0
