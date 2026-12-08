"""Train on synthetic EEG and compare pruned, fused and int8 CPU variants."""
import argparse
import io
from statistics import median
from time import perf_counter_ns

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from eeg_edge.deploy import fuse_for_inference, prune_channels, quantize_cpu
from eeg_edge.model import ForecastNet
from eeg_edge.signals import denoise, synthesize


def windows(size: int, length: int, seed: int) -> tuple[Tensor, Tensor, float, float]:
    noisy, clean, labels = synthesize(size, length, seed)
    filtered = np.stack([denoise(row, 128) for row in noisy])
    # Exclude edge samples for denoising scores. The actual model sees each full past window.
    region = slice(8, -8)
    raw_error = float(np.mean((noisy[:, region] - clean[:, region]) ** 2))
    filtered_error = float(np.mean((filtered[:, region] - clean[:, region]) ** 2))
    return torch.from_numpy(filtered[:, None, :]), torch.from_numpy(labels), raw_error, filtered_error


def train(model: ForecastNet, inputs: Tensor, labels: Tensor, epochs: int) -> None:
    generator = torch.Generator().manual_seed(42)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.005)
    model.train()
    for _ in range(epochs):
        for batch in torch.randperm(len(inputs), generator=generator).split(16):
            loss = F.mse_loss(model(inputs[batch]), labels[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    model.eval()


@torch.inference_mode()
def measure(model: nn.Module, inputs: Tensor, labels: Tensor, repeats: int) -> tuple[int, float, float]:
    state = io.BytesIO()
    torch.save(model.state_dict(), state)
    sample = inputs[:1]
    for _ in range(10):
        model(sample)
    timings = []
    for _ in range(repeats):
        start = perf_counter_ns()
        model(sample)
        timings.append((perf_counter_ns() - start) / 1e3)
    return state.tell(), median(timings), float(F.mse_loss(model(inputs), labels))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--windows", type=int, default=96, help="number of training windows")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--repeats", type=int, default=100)
    args = parser.parse_args()
    if args.windows < 8 or min(args.epochs, args.repeats) < 1:
        parser.error("Require at least eight training windows and positive epochs and repeats")
    torch.set_num_threads(1)
    torch.manual_seed(19)
    train_x, train_y, _, _ = windows(args.windows, 128, 10)
    test_x, test_y, raw_mse, filtered_mse = windows(32, 128, 29)
    model = ForecastNet()
    train(model, train_x, train_y, args.epochs)
    pruned = prune_channels(model, 12)
    variants = {
        "FP32": model,
        "Pruned FP32": pruned,
        "Pruned + fused FP32": fuse_for_inference(pruned),
        "Pruned + fused int8": quantize_cpu(pruned, train_x),
    }
    print(f"VMD sample MSE (raw -> reconstructed): {raw_mse:.6f} -> {filtered_mse:.6f}")
    print(f"CPU threads={torch.get_num_threads()}, backend={torch.backends.quantized.engine}, batch=1")
    print("Variant | Serialized state bytes | Median inference (us) | Forecast MSE")
    for name, variant in variants.items():
        size, latency, mse = measure(variant, test_x, test_y, args.repeats)
        print(f"{name} | {size} | {latency:.2f} | {mse:.6f}")


if __name__ == "__main__":
    main()
