# Hardware & Inference Benchmarks

All numbers below were measured on `katagomo_b24c256h8tflrs.bin.gz` (Gom2026 Freestyle 15×15 Transformer).

## 1. RTX 5090D v2 (SM 12.0, 170 SMs, 24 GB GDDR7, 575 W TDP)

### Accuracy vs FP32 ONNX Reference (85 Real Freestyle 15×15 Positions)

| Backend / Quant Mode | Top-1 Agreement | Policy KL | Value MeanP Diff | Notes |
|---|---:|---:|---:|---|
| **`FASTCUDA INT8` (our default)** | **100.0%** | **0.001648** | **0.005393** | Best accuracy AND fastest; 2.5× lower KL than upstream `perf_int8_mx8` |
| Upstream `perf_int8_mx8` | — | ~0.0041 | — | Higher KL due to MX8 quantization |
| `FP8 Attention` | degraded | 0.0495 | — | Rejected for selfplay data |
| `NVFP4` (RTN / Block-16 GPTQ `BWQ1`) | degraded | 0.014–0.071 | — | Unclipped SwiGLU activation spikes (`max=224`); rejected for selfplay data |

### Throughput (SM 12.0, 170 SMs)

| Benchmark | Config | Throughput | GPU Util / Power |
|---|---|---:|---|
| Upstream default `FASTCUDA` | default batching | `24,962 pos/s` | baseline |
| **Patched `FASTCUDA INT8` (Pinned + NHWC)** | `microB=85, S=2` | **`37,818 pos/s`** (+51.5%) | peak synthetic |
| **Steady-state Selfplay (`400v/100v`, `cheapSearchProb=0.75`)** | `S=2, B=85, G=340` | **`27,183+ pos/s` (~400 games/min)** | `575 W / 575 W` TDP wall, `avgB=82.3/85` |

## 2. 2× NVIDIA A100 80GB PCIe (SM 8.0, 108 SMs/card, 300 W/card TDP)

| Benchmark | Config | Throughput | GPU Util / Power |
|---|---|---:|---|
| `1× A100` (`FASTCUDA INT8`, `sm_80`) | `S=2, B=54` | `10,980 pos/s` | 100%, `295 W` |
| **`2× A100` steady-state Selfplay (`400v/100v`)** | `S=4, B=54, G=432` | **`21,089–23,399 pos/s`** (`1.92×` scaling) | 99–100%, `300 W/card` TDP wall, `avgB=53.99/54` |

## 3. Data Yield Calibration (`400v / 100v`, `cheapSearchProb = 0.75`)

- Observed yield: **`327.6` NN evaluations per `.npz` training row** (`~145 bytes/row` compressed without SGFs).
- Verified 6-hour overnight run on `2× A100`: `119,400` games, `501.2M` NN evals → **`1,529,761` rows** (`211.7 MB`).
- Combined `1× 5090D v2 + 2× A100` sustained production rate: **~12–13M rows/day** (~2.4 days for Rapfi paper's 30.8M baseline).
