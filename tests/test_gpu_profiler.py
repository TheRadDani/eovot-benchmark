import importlib
import sys
from types import SimpleNamespace
import pytest
from eovot.profiling import gpu


class NVMLError(Exception): pass
class NotSupported(NVMLError): pass


@pytest.fixture
def nvml(monkeypatch):
    backend = SimpleNamespace(NVMLError=NVMLError, NVMLError_NotSupported=NotSupported,
        nvmlInit=lambda: None, nvmlShutdown=lambda: None,
        nvmlDeviceGetHandleByIndex=lambda i: i,
        nvmlDeviceGetPowerUsage=lambda h: 10000,
        nvmlDeviceGetMemoryInfo=lambda h: SimpleNamespace(used=128*1024**2))
    monkeypatch.setitem(sys.modules, 'pynvml', backend)
    return backend


def test_missing(monkeypatch):
    monkeypatch.setitem(sys.modules, 'pynvml', None)
    with pytest.raises(gpu.GPUNotAvailableError): gpu.GPUProfiler()


def fail(): raise NVMLError('unavailable')


def test_init_failure(nvml):
    nvml.nvmlInit = fail
    with pytest.raises(gpu.GPUNotAvailableError): gpu.GPUProfiler()


def test_handle_failure_cleanup(nvml):
    calls=[]
    nvml.nvmlDeviceGetHandleByIndex=lambda i: fail()
    nvml.nvmlShutdown=lambda: calls.append(True)
    with pytest.raises(gpu.GPUNotAvailableError): gpu.GPUProfiler(99)
    assert calls == [True]


def test_measurement(nvml, monkeypatch):
    times=iter([1.,1.1])
    powers=iter([10000,20000])
    monkeypatch.setattr(gpu.time,'perf_counter',lambda: next(times))
    nvml.nvmlDeviceGetPowerUsage=lambda h: next(powers)
    with gpu.GPUProfiler() as p:
        p.start_frame()
        assert p.end_frame()==pytest.approx(1500)
        r=p.summary('tracker')
        assert r.peak_gpu_memory_mb==128
        assert r.mean_gpu_power_w==pytest.approx(15)
        assert r.total_gpu_energy_j==pytest.approx(1.5)
        p.reset()
        with pytest.raises(ValueError): p.summary()
        with pytest.raises(RuntimeError): p.end_frame()


def test_partial(nvml):
    def unsupported(h): raise NotSupported()
    nvml.nvmlDeviceGetPowerUsage=unsupported
    with gpu.GPUProfiler() as p:
        p.start_frame(); assert p.end_frame() is None
        r=p.summary()
        assert r.total_gpu_energy_j is None and r.peak_gpu_memory_mb==128


def test_aggregate():
    a=gpu.GPUProfilingResult('x',1,10,10,1,1000,.1)
    b=gpu.GPUProfilingResult('x',2,20,20,4,2000,.2)
    r=gpu.aggregate_gpu('x',[a,b])
    assert r.frame_count==3 and r.peak_gpu_memory_mb==20
    assert r.total_gpu_energy_j==5 and r.mean_gpu_power_w==pytest.approx(5/.3)
    assert gpu.aggregate_gpu('x',[a,None]) is None
