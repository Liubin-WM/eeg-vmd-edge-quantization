"""Compact one-dimensional convolution and bidirectional LSTM forecaster."""
import torch
from torch import Tensor, nn
from torch.ao.quantization import DeQuantStub, QuantStub


class ForecastNet(nn.Module):
    def __init__(self, channels: int = 24, hidden: int = 24) -> None:
        super().__init__()
        self.quantize_input = QuantStub()
        self.conv = nn.Conv1d(1, channels, 5, padding=2, bias=False)
        self.norm = nn.BatchNorm1d(channels)
        self.act = nn.ReLU()
        self.dequantize_features = DeQuantStub()
        self.temporal = nn.LSTM(channels, hidden, batch_first=True, bidirectional=True)
        self.predict = nn.Linear(2 * hidden, 1)

    def forward(self, inputs: Tensor) -> Tensor:
        features = self.act(self.norm(self.conv(self.quantize_input(inputs))))
        sequence = self.dequantize_features(features).transpose(1, 2).contiguous()
        _, (hidden, _) = self.temporal(sequence)
        summary = torch.cat((hidden[0], hidden[1]), dim=-1)
        return self.predict(summary).squeeze(-1)
