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

## 4. MCTS Selfplay `NNEvaluator` Acceleration (SM 12.0 RTX 5090 D v2, CUDA 13.5, `b24c256h8tflrs`, `int8`)

Paired ABBA (`A1_base`, `B1_opt`, `B2_opt`, `A2_base`, 75 s SIGINT + graceful drain, `selfplay_f15_5090dv2_gold.cfg`, `G=340, B=85, S=2`):

| Mode | Logical Non-Cache Evals/s (end-to-end incl. startup/drain) | GPU NN Rows/s | Tactical Short-Circuit | `avgB` | Partial Batches |
|---|---:|---:|---:|---:|---:|
| Baseline (`NO_SHORTCIRCUIT/COALESCE/FASTSERVE=1`) | `24,443 /s` (`24,061`, `24,825`) | `24,443 /s` | `0.00%` | `82.35 / 85` | `1,042.5 (4.3%)` |
| **Optimized `NNEvaluator` (PR #11 default ON)** | **`27,229 /s` (`+11.40%`)** (`27,092`, `27,366`) | **`25,436 /s` (`+4.06%`)** | **`6.59%`** | **`83.58 / 85`** | **`579.5 (2.4%)`** |

End-to-end accuracy & deadlock guard (`tests/verify_mcts_nneval_parity.py`, 37 Freestyle positions = 5 tactical/midgame + 32 real `.npz` boards):
- 1-visit exact parity (all optimizations ON vs legacy): `v1_max_wr_diff = 0.0`, `v1_max_pol_diff = 0.0`, `short_circuit_hits_v1 = 4`
- Multi-visit (32 visits) root policy parity & tactical soundness: `mv_coalesce_fastserve_pol_diff = 0.0`, `mv_all_pol_diff = 0.0`, `short_circuit_hits_multi = 13`
- Low-concurrency deadlock guard (`numAnalysisThreads = 1, B = 85, S = 2`): `single_thread_wr_diff = 0.0`
- Zero regression on `evalraw` (`tests/verify_evalraw_accuracy.py`, 65 boards): `pass = true`, all parity diffs `0.0` (`d4_pol = 2.98e-8`)

## 5. Bitpacked `uint8_t[225]` V101 Spatial H2D + GPU-Side D4 Symmetry (SM 12.0 RTX 5090 D v2, CUDA 13.5, `b24c256h8tflrs`, `int8`)

Replaces 19.8 KB/board `float32[225×22]` spatial CPU encoding + AVX2 D4 symmetry copy + 1.68 MB PCIe H2D with a 384-byte/board (`BoardInputU8`) bitpacked input (`uint8_t[225]` + `uint8_t sym` + `float[39]`, **88× smaller spatial buffer**, **52× smaller single-DMA H2D**) unpacked with GPU-side D4 symmetry in `stemPackSmemU8SymKernel<15, SPLITS>`:

| Workload | Legacy `float32` + CPU Symmetry (`NO_U8_SPATIAL=1`) | **Bitpacked U8 + GPU Symmetry (default)** | Net Gain |
|---|---:|---:|---:|
| **`evalraw` 8-sym** (`30,000` real boards = `240,000` evals, `B=170, S=2`, ABBA) | `29,187.9 evals/s` (`27,733.4` NN/s) | **`30,573.3 evals/s`** (`29,049.7` NN/s) | **`+4.75%`** |
| **MCTS `selfplay`** (`selfplay_f15_5090dv2_gold.cfg`, `G=340, B=85, S=2`, 75 s + drain ABBA, stacked on MCTS `NNEvaluator` opt) | `27,047.7 logical/s` (`25,233.8` GPU/s) | **`27,602.6 logical/s`** (`25,744.9` GPU/s) | **`+2.05%`** |

Bit-exact accuracy guard (`tests/verify_u8_spatial_parity.py`, `python3 -O`, 89 boards × 8 symmetries + 5 analysis queries covering Freestyle/Standard/Renju/VCF/move-history):
- `evalraw` `B=85` (`graphExecU8`) 8-symmetry parity: `val_max_diff = 0.0`, `pol_max_diff = 0.0`
- `evalraw` `B=170` (`chunkGraphExecsU8`) 8-symmetry parity: `val_max_diff = 0.0`, `pol_max_diff = 0.0`
- `analysis` `NNEvaluator` parity (all 7 binary bits `0..6`): `wr_max_diff = 0.0`, `pol_max_diff = 0.0`
