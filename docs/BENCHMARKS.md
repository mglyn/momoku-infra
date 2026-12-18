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

## 2. Data Yield Calibration (`400v / 100v`, `cheapSearchProb = 0.75`)

- Observed yield: **`327.6` NN evaluations per `.npz` training row** (`~145 bytes/row` compressed without SGFs).
- Sustained single-card SM 12.0 (RTX 5090 / RTX 5090 D v2) selfplay rate (`27,183+ pos/s`): **~7.1M rows/day** (`~400 games/min`).

## 3. Offline 8-Symmetry Teacher Labeling (`evalraw`, SM 12.0 RTX 5090, `b24c256h8tflrs`, `int8`, `vcf=1`)

| Pipeline | Config | `avgB` | GPU Active / Bubble (`nsys`) | Steady-State Throughput | Notes |
|---|---|---:|---:|---:|---|
| Legacy `NNEvaluator` `evalraw` + 10-shard subprocess restarts | `B=85, S=2, T=170` | `48.4 / 85` (57%) | `96.54%` (`43%` wasted pad slots) | `19,817–22,212 evals/s` | 8× redundant `fillRow` & VCF, `uint8` lossy policy quant, 27× process restarts |
| **Direct-Engine Persistent Streaming `evalraw` + `label_teacher_stream.py`** | **`B=170 (microB=85), S=2, -stdio`** | **`169.99 / 170` (99.99%)** | **`99.30%` / `0.70%` bubble** | **`31,182–31,374 evals/s`** (`+57%` end-to-end) | 1× VCF & `fillRow`, full `float32` engine policy (zero `uint8` `policyQuant` loss; cached `.npz` stores `teacher_pol` as `float16`), `5.2%` exact tactical short-circuit (`0.0` diff), 3-stage Disk/CPU/GPU overlap (`200k` real boards = `1.6M` evals verified end-to-end) |

Accuracy guard (`tests/verify_evalraw_accuracy.py`, 256 real Freestyle positions + 1 synthetic immediate-5-in-a-row case = 257 positions):
- Tactical short-circuit vs full NN: `max_diff = 0.0`
- `-stdio` pipe & `-manifest` vs file mode: `max_diff = 0.0`
- 8-way D4 symmetry equivariance: `val_max_diff = 0.0`, `pol_max_diff = 2.98e-8`
