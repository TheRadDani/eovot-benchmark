import pytest
from tests.test_engine import ConstantTracker, SyntheticDataset, NUM_FRAMES
from tests.test_gpu_profiler import nvml, NVMLError
from eovot.benchmark.engine import BenchmarkEngine, BenchmarkResult
from eovot.profiling.gpu import GPUProfiler
from eovot.profiling.device_sim import DeviceSimulator


def test_engine_roundtrip(nvml, tmp_path):
    with GPUProfiler() as gpu:
        result=BenchmarkEngine(False, gpu_profiler=gpu).run(ConstantTracker(),SyntheticDataset(3))
        assert result.gpu_profiling.frame_count==3*(NUM_FRAMES-1)
        assert all(s.gpu_profiling.frame_count==NUM_FRAMES-1 for s in result.sequence_results)
        assert result.mean_iou==pytest.approx(1)
        assert BenchmarkResult.load(result.save(tmp_path/'gpu.json')).gpu_profiling==result.gpu_profiling
        sim=DeviceSimulator()
        cpu=result.sequence_results[0].profiling
        jetson=sim.simulate(cpu,'jetson_nano',gpu_profiling=result.gpu_profiling)
        assert jetson.measured_gpu_power_w==pytest.approx(10)
        assert jetson.estimated_energy_mj_per_frame==sim.simulate(cpu,'jetson_nano').estimated_energy_mj_per_frame
        assert sim.simulate(cpu,'rpi4',gpu_profiling=result.gpu_profiling).measured_gpu_power_w is None


def test_cpu_legacy():
    result=BenchmarkEngine(False).run(ConstantTracker(),SyntheticDataset(1))
    assert result.gpu_profiling is None
    assert 'gpu_profiling' not in result.to_dict()['summary']
    assert BenchmarkResult.from_dict(result.to_dict()).gpu_profiling is None


def test_device_lost(nvml):
    def lost(h): raise NVMLError('lost')
    nvml.nvmlDeviceGetPowerUsage=lost
    with GPUProfiler() as gpu, pytest.warns(RuntimeWarning,match='GPU profiling disabled'):
        result=BenchmarkEngine(False,gpu_profiler=gpu).run(ConstantTracker(),SyntheticDataset(2))
    assert result.gpu_profiling is None and result.mean_iou==pytest.approx(1)
