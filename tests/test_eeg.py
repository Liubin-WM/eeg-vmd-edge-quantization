import numpy as np
import pytest
import torch
from torch import nn
from torch.ao.nn.quantized import dynamic

from eeg_edge.benchmark import measure, train
from eeg_edge.deploy import fuse_for_inference, prune_channels, quantize_cpu
from eeg_edge.model import ForecastNet
from eeg_edge.signals import denoise, synthesize


@pytest.mark.parametrize("length", [128, 129])
def test_vmd_keeps_length_and_reduces_synthetic_interference(length):
    noisy, clean, labels = synthesize(2, length, 2)
    filtered = denoise(noisy[0], 128)
    assert labels.shape == (2,)
    assert filtered.shape == (length,)
    inner = slice(8, -8)
    assert np.mean((filtered[inner] - clean[0, inner])**2) < np.mean((noisy[0, inner] - clean[0, inner])**2)


def test_train_and_structural_prune():
    torch.manual_seed(7)
    model = ForecastNet(8, 6)
    inputs = torch.randn(16, 1, 48)
    labels = torch.randn(16)
    before = model.conv.weight.detach().clone()
    train(model, inputs, labels, 2)
    assert not torch.equal(model.conv.weight, before)
    pruned = prune_channels(model, 4)
    assert pruned.conv.weight.shape[0] == 4
    assert pruned.temporal.weight_ih_l0_reverse.shape[1] == 4
    assert sum(p.numel() for p in pruned.parameters()) < sum(p.numel() for p in model.parameters())
    torch.testing.assert_close(prune_channels(model, 8)(inputs), model(inputs))


def test_fusion_preserves_the_float_output():
    source = ForecastNet(8, 8).eval()
    data = torch.randn(4, 1, 64)
    fused = fuse_for_inference(source)
    assert isinstance(fused.norm, nn.Identity)
    torch.testing.assert_close(fused(data), source(data), rtol=1e-5, atol=1e-6)


def test_int8_calibration_and_benchmark():
    torch.manual_seed(12)
    model = ForecastNet().eval()
    data = torch.randn(8, 1, 64)
    predicted = quantize_cpu(model, data)
    assert predicted.conv.weight().dtype == torch.qint8
    assert isinstance(predicted.temporal, dynamic.LSTM)
    assert predicted.predict.weight().dtype == torch.qint8
    result = predicted(data)
    assert result.shape == (8,)
    torch.testing.assert_close(result, model(data), rtol=0.15, atol=0.02)
    assert measure(predicted, data, torch.zeros(8), 3)[0] < measure(model, data, torch.zeros(8), 3)[0]
