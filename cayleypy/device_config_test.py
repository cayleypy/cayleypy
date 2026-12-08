import pytest
import torch

from cayleypy.device_config import DeviceConfig


def test_numbered_cuda_device(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)

    cfg = DeviceConfig.create(device="cuda:1")
    assert cfg.device == torch.device("cuda:1")
    assert cfg.gpu_devices == [torch.device("cuda:1")]
    assert cfg.num_gpus == 1


def test_numbered_cuda_device_out_of_range(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)

    with pytest.raises(ValueError, match="not available"):
        DeviceConfig.create(device="cuda:2")


def test_numbered_cuda_device_invalid_index(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)

    with pytest.raises(ValueError, match="Invalid CUDA device"):
        DeviceConfig.create(device="cuda:abc")


def test_numbered_cuda_device_rejects_multiple_num_gpus(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)

    with pytest.raises(ValueError, match="only supports num_gpus"):
        DeviceConfig.create(device="cuda:1", num_gpus=2)
