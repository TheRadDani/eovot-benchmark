"""Optional NVML device-wide sampling (not tracker-exclusive measurements)."""
from dataclasses import dataclass
from typing import Optional
import importlib
import time


class GPUNotAvailableError(RuntimeError):
    """NVML or the requested device is unavailable."""


@dataclass
class GPUProfilingResult:
    tracker_name: str
    frame_count: int
    peak_gpu_memory_mb: Optional[float]
    mean_gpu_power_w: Optional[float]
    total_gpu_energy_j: Optional[float]
    energy_per_frame_mj: Optional[float]
    total_duration_s: float


class GPUProfiler:
    def __init__(self, device_index=0):
        self._nvml = None
        try:
            nvml = importlib.import_module('pynvml')
            nvml.nvmlInit()
            self._nvml = nvml
            self._handle = nvml.nvmlDeviceGetHandleByIndex(device_index)
        except (ImportError, OSError) as exc:
            self.close()
            raise GPUNotAvailableError(str(exc)) from exc
        except Exception as exc:
            self.close()
            if isinstance(exc, getattr(locals().get('nvml'), 'NVMLError', ())):
                raise GPUNotAvailableError(str(exc)) from exc
            raise
        self.reset()

    def close(self):
        nvml, self._nvml = self._nvml, None
        if nvml is not None:
            try:
                nvml.nvmlShutdown()
            except nvml.NVMLError:
                pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def reset(self):
        self._t0 = None
        self._power0 = None
        self._rows = []

    def _sample(self, fn):
        if self._nvml is None:
            raise GPUNotAvailableError('NVML profiler is closed')
        try:
            return fn()
        except self._nvml.NVMLError as exc:
            if isinstance(exc, self._nvml.NVMLError_NotSupported):
                return None
            raise GPUNotAvailableError(str(exc)) from exc

    def _power(self):
        value = self._sample(lambda: self._nvml.nvmlDeviceGetPowerUsage(self._handle))
        return None if value is None else value / 1000.0

    def start_frame(self):
        self._power0 = self._power()
        self._t0 = time.perf_counter()

    def end_frame(self) -> Optional[float]:
        if self._t0 is None:
            raise RuntimeError('end_frame() called before start_frame()')
        elapsed = time.perf_counter() - self._t0
        self._t0 = None
        power1 = self._power()
        memory = self._sample(lambda: self._nvml.nvmlDeviceGetMemoryInfo(self._handle).used)
        energy = None if self._power0 is None or power1 is None else (self._power0 + power1) / 2 * elapsed
        self._rows.append((elapsed, energy, None if memory is None else memory / 1024**2))
        return None if energy is None else energy * 1000

    def summary(self, tracker_name='unknown'):
        if not self._rows:
            raise ValueError('No frames profiled.')
        duration = sum(r[0] for r in self._rows)
        energies = [r[1] for r in self._rows]
        memory = [r[2] for r in self._rows]
        total = sum(energies) if all(e is not None for e in energies) else None
        peak = max(memory) if all(m is not None for m in memory) else None
        return GPUProfilingResult(tracker_name, len(self._rows), peak,
                                  total / duration if total is not None and duration > 0 else None,
                                  total, total * 1000 / len(self._rows) if total is not None else None, duration)


def aggregate_gpu(tracker_name, results):
    """Return complete-run metrics only; missing sequence data is not zero."""
    results = list(results)
    if not results or any(r is None for r in results):
        return None
    count = sum(r.frame_count for r in results)
    duration = sum(r.total_duration_s for r in results)
    total = sum(r.total_gpu_energy_j for r in results) if all(r.total_gpu_energy_j is not None for r in results) else None
    peak = max(r.peak_gpu_memory_mb for r in results) if all(r.peak_gpu_memory_mb is not None for r in results) else None
    return GPUProfilingResult(tracker_name, count, peak,
                              total / duration if total is not None and duration > 0 else None,
                              total, total * 1000 / count if total is not None and count else None, duration)
