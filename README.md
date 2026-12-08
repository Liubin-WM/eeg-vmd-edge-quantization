# EEG VMD and edge quantization

A reproducible CPU benchmark for denoising synthetic EEG-like signals, forecasting the next sample, and measuring how structural pruning, operator fusion and int8 weights affect a compact sequence model.

~~~mermaid
flowchart LR
    N[Seeded noisy time windows] --> M[VMD and mode selection]
    M --> T[Train FP32 Conv1D and BiLSTM]
    T --> P[L1 channel pruning]
    P --> F[Conv BN ReLU fusion]
    F --> Q[Static conv and dynamic recurrent int8]
    T --> E[Measure size, median latency and forecast MSE]
    P --> E
    F --> E
    Q --> E
~~~

## Quickstart

Use Python 3.10–3.13 and a CPU PyTorch build with a quantization backend. The benchmark below used PyTorch 2.7.1 and its x86 backend.

~~~bash
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m eeg_edge.benchmark
python -m pytest -v
~~~

## Experimental design

- The generator combines two low-frequency oscillations with line-like interference and noise. The label is the first clean sample after the input window.
- VMD is provided by sktime. Dominant-frequency selection determines which modes to reconstruct. The bidirectional recurrent layer only sees samples inside the completed input window.
- L1 pruning physically removes convolution and normalization channels and the corresponding input columns in both LSTM directions. The pruned model is measured without fine-tuning.
- Fusion is applied in evaluation mode. Static quantization calibrates the fused convolution on training windows. Dynamic quantization packs the LSTM and linear weights. All deployment variants share a held-out synthetic evaluation set.

## Measured results

Windows CPU, one PyTorch thread, batch size one, 10 warm-up calls and median of 100 timed forwards. Serialized size is an in-memory state dictionary. Latency excludes VMD preprocessing.

| Variant | Serialized state (bytes) | Median latency (µs) | Forecast MSE |
| --- | ---: | ---: | ---: |
| FP32 | 44915 | 388.85 | 0.069495 |
| Pruned FP32 | 35187 | 378.50 | 0.214221 |
| Pruned + fused FP32 | 33919 | 370.50 | 0.214221 |
| Pruned + fused int8 | 16231 | 4277.50 | 0.212913 |

VMD reduced held-out signal reconstruction MSE from 0.342111 to 0.016292 on the scored region. The int8 state was about 64% smaller than the original FP32 state and slower for this short batch-one workload. Pruning without fine-tuning increased forecast MSE.

These measurements characterize a small synthetic workload. **5 tests passed**, including retained signal length, noise reduction, structural pruning, float equivalence after fusion, and execution with int8 convolution and recurrent weights.

## Provenance

This PyTorch implementation was written independently for the synthetic benchmark. [VMD method](https://doi.org/10.1109/TSP.2013.2288675) · [sktime VMD](https://www.sktime.net/docs/api-reference/sktimetransformationsvmdvmdtransformer/)
