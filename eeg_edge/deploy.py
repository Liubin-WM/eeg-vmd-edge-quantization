"""Physically remove channels, fuse operators, and quantize the CPU inference graph."""
from copy import deepcopy

import torch
from torch import Tensor, nn
from torch.ao import quantization

from eeg_edge.model import ForecastNet


@torch.no_grad()
def prune_channels(model: ForecastNet, keep: int) -> ForecastNet:
    """Keep the highest-L1 convolutional channels and shrink downstream matrices."""
    channels = model.conv.out_channels
    if not 1 <= keep <= channels:
        raise ValueError("keep must be between one and the original channel count")
    weights = model.conv.weight
    selected = weights.abs().sum((1, 2)).argsort(descending=True, stable=True)[:keep].sort().values
    output = ForecastNet(keep, model.temporal.hidden_size).to(device=weights.device, dtype=weights.dtype)
    output.conv.weight.copy_(weights[selected])
    for name in ("weight", "bias", "running_mean", "running_var"):
        getattr(output.norm, name).copy_(getattr(model.norm, name)[selected])
    output.norm.num_batches_tracked.copy_(model.norm.num_batches_tracked)
    reduced = model.temporal.state_dict()
    for name in ("weight_ih_l0", "weight_ih_l0_reverse"):
        reduced[name] = reduced[name][:, selected]
    output.temporal.load_state_dict(reduced)
    output.predict.load_state_dict(model.predict.state_dict())
    return output.train(model.training)


def fuse_for_inference(model: ForecastNet) -> ForecastNet:
    fused = deepcopy(model).cpu().eval()
    quantization.fuse_modules(fused, ["conv", "norm", "act"], inplace=True)
    return fused


@torch.no_grad()
def quantize_cpu(model: ForecastNet, calibration: Tensor) -> nn.Module:
    """Calibrate static convolution and pack dynamic LSTM and linear weights."""
    if calibration.ndim != 3 or calibration.size(0) == 0:
        raise ValueError("Calibration needs a nonempty [batch, channels, length] tensor")
    engine = torch.backends.quantized.engine
    if engine not in {"x86", "fbgemm", "qnnpack", "onednn"}:
        raise RuntimeError("Choose a supported PyTorch CPU quantization engine before conversion")
    result = quantization.quantize_dynamic(fuse_for_inference(model), {nn.LSTM, nn.Linear},
                                           dtype=torch.qint8)
    config = quantization.get_default_qconfig(engine)
    for part in (result.quantize_input, result.conv, result.dequantize_features):
        part.qconfig = config
    quantization.prepare(result, inplace=True)
    for batch in calibration.cpu().split(16):
        result(batch)
    quantization.convert(result, inplace=True)
    return result
