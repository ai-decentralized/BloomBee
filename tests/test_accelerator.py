import contextlib

import pytest
import torch

from bloombee.flexgen_utils.DeviceType import DeviceType
from bloombee.flexgen_utils.ExecutionEnv import ExecutionEnv
from bloombee.utils import accelerator
from bloombee.utils.cuda_graphs import make_inference_graphed_callable


def test_device_type_convert_mps():
    assert DeviceType.convert("mps") is DeviceType.MPS
    assert DeviceType.convert("cuda") is DeviceType.CUDA
    assert DeviceType.convert("cpu") is DeviceType.CPU


def test_default_device_type_prefers_cuda_then_mps(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(accelerator, "mps_available", lambda: True)
    assert accelerator.default_device_type() == "cuda"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert accelerator.default_device_type() == "mps"
    monkeypatch.setattr(accelerator, "mps_available", lambda: False)
    assert accelerator.default_device_type() == "cpu"


def test_is_accelerator_helpers():
    cpu_tensor = torch.zeros(1)
    assert not accelerator.is_accelerator_tensor(cpu_tensor)
    assert accelerator.is_accelerator_device("cuda:0")
    assert accelerator.is_accelerator_device(torch.device("mps"))
    assert not accelerator.is_accelerator_device("cpu")


def test_cpu_helpers_are_noops():
    accelerator.synchronize("cpu")
    accelerator.empty_cache("cpu")
    assert accelerator.memory_allocated("cpu") == 0
    assert accelerator.make_stream("cpu") is None
    assert accelerator.make_stream("mps") is None
    with accelerator.stream_context(None) as ctx:
        assert ctx is None
    assert isinstance(accelerator.stream_context(None), contextlib.nullcontext)


@pytest.mark.parametrize("device_type", ["cpu", "mps"])
def test_execution_env_gpu_slot(tmp_path, device_type):
    env = ExecutionEnv.create(str(tmp_path / "offload"), device_type=device_type)
    try:
        assert env.gpu.dev.type == device_type
        assert env.gpu.device_type is DeviceType.convert(device_type)
        assert env.cpu.dev.type == "cpu"
    finally:
        env.close_copy_threads()


def test_graphed_callable_falls_back_to_eager_off_cuda():
    def fn(x):
        return x + 1

    assert make_inference_graphed_callable(fn, sample_args=(torch.zeros(2),)) is fn
