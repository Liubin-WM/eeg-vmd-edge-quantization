"""Seeded signals and a VMD reconstruction with explicit band selection."""
import numpy as np
from numpy.typing import NDArray
from sktime.transformations.series.vmd import VmdTransformer


def denoise(signal: NDArray, rate: float, band: tuple[float, float] = (4, 30)) -> NDArray:
    """Reconstruct modes with dominant frequencies inside a target band."""
    signal = np.asarray(signal, dtype=np.float64)
    low, high = band
    if signal.ndim != 1 or len(signal) < 16 or not np.isfinite(signal).all():
        raise ValueError("Expected a finite, one-dimensional signal with at least 16 samples")
    if not 0 <= low < high <= rate / 2:
        raise ValueError("The band must lie between zero and Nyquist")
    # Explicitly pad odd lengths to keep the decomposition aligned.
    padded = np.pad(signal, (0, 1), mode="edge") if len(signal) % 2 else signal
    columns = np.asarray(VmdTransformer(K=4, alpha=2000, init=1).fit_transform(padded[:, None]))
    frequencies = np.fft.rfftfreq(len(padded), 1 / rate)
    peaks = frequencies[np.abs(np.fft.rfft(columns, axis=0)).argmax(axis=0)]
    return columns[:, (peaks >= low) & (peaks <= high)].sum(axis=1)[:len(signal)].astype(np.float32)


def synthesize(count: int, length: int, seed: int, rate: int = 128) -> tuple[NDArray, NDArray, NDArray]:
    """Return noisy histories, clean histories, and the clean sample immediately after each window."""
    if count < 1 or length < 16 or rate < 104:
        raise ValueError("Use at least one window, 16 samples, and a rate of 104 Hz or higher")
    rng = np.random.default_rng(seed)
    times = np.arange(length + 1) / rate
    freq = rng.uniform(8, 12, (count, 1))
    phases = rng.uniform(0, 2 * np.pi, (count, 3))
    alpha = np.sin(2 * np.pi * freq * times + phases[:, [0]])
    beta = 0.35 * np.sin(2 * np.pi * 19 * times + phases[:, [1]])
    clean = alpha + beta
    interference = 0.8 * np.sin(2 * np.pi * 47 * times[:-1] + phases[:, [2]])
    noisy = clean[:, :-1] + interference + rng.normal(0, 0.14, (count, length))
    return noisy.astype(np.float32), clean[:, :-1].astype(np.float32), clean[:, -1].astype(np.float32)
