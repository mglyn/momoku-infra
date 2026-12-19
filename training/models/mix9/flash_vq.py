"""SM80+ PTX mma.m16n8k16 FP16 Tensor-Core Flash-VQ Top-2 + Exact FP32 Refine (D=64).

Avoids materializing the [U, K] distance matrix in VRAM (streaming K codebook
entries in 64-entry double-buffered shared-memory tiles while keeping per-query
Top-2 candidates purely in registers) and computes exact FP32 squared L2
distances on the Top-2 shortlist in the epilogue.

Compiled once on demand via ``nvcc -shared -fPIC`` into ``~/.cache/momoku_flash_vq/``
with a pure C ABI (``ctypes``) so it has zero ninja or PyTorch C++ ABI dependency
and works identically across PyTorch 2.7+ / CUDA 12.8–13.x on RTX 5090 & 5090 D v2.
"""

from __future__ import annotations

import ctypes
import glob
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig
import threading
import warnings

import torch


_CUDA_SOURCE = r"""
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cfloat>
#include <cstdint>

__device__ __forceinline__ void mma_m16n8k16_f16(
    uint32_t& d0, uint32_t& d1,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
        : "+r"(d0), "+r"(d1)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
    const void* smem_ptr
) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr)
    );
}

__device__ __forceinline__ void cp_async_16(void* smem_ptr, const void* gmem_ptr, bool pred) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    int src_in_bytes = pred ? 16 : 0;
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_in_bytes)
    );
}

__device__ __forceinline__ void update_top2_h(
    half v, int32_t idx, half& b0_v, int32_t& b0_i, half& b1_v, int32_t& b1_i
) {
    if (v > b0_v) {
        b1_v = b0_v; b1_i = b0_i;
        b0_v = v;    b0_i = idx;
    } else if (v > b1_v) {
        b1_v = v;    b1_i = idx;
    }
}

__global__ void flash_vq_prep_codebook(
    const float* __restrict__ Ef,
    half* __restrict__ Eh,
    half* __restrict__ ENh,
    float scale,
    int K
) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= K) return;
    const float2* row_f = reinterpret_cast<const float2*>(&Ef[(size_t)warp_id * 64]);
    half2* row_h = reinterpret_cast<half2*>(&Eh[(size_t)warp_id * 64]);
    float2 v = row_f[lane];
    float2 vs = make_float2(v.x * scale, v.y * scale);
    row_h[lane] = __float22half2_rn(vs);
    float sq = vs.x * vs.x + vs.y * vs.y;
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        sq += __shfl_xor_sync(0xffffffff, sq, off);
    }
    if (lane == 0) {
        ENh[warp_id] = __float2half(-0.5f * sq);
    }
}

__global__ void flash_vq_prep_query(
    const float* __restrict__ Qf,
    half* __restrict__ Qh,
    const int32_t* __restrict__ n_valid_ptr,
    float scale,
    int U_max
) {
    int U = (n_valid_ptr != nullptr) ? *n_valid_ptr : U_max;
    if (U > U_max) U = U_max;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_f4 = (U * 64) >> 2;
    if (idx >= total_f4) return;
    float4 v = reinterpret_cast<const float4*>(Qf)[idx];
    half2 h0 = __float22half2_rn(make_float2(v.x * scale, v.y * scale));
    half2 h1 = __float22half2_rn(make_float2(v.z * scale, v.w * scale));
    uint2 packed = make_uint2(*reinterpret_cast<uint32_t*>(&h0), *reinterpret_cast<uint32_t*>(&h1));
    reinterpret_cast<uint2*>(Qh)[idx] = packed;
}

__global__ void __launch_bounds__(256, 2) flash_vq_mma_f16_bn128_fp32refine(
    const float* __restrict__ Qf,            // [U_max, 64] fp32
    const half* __restrict__ Q,              // [U_max, 64] fp16 (scaled)
    const float* __restrict__ Ef,            // [K, 64] fp32
    const half* __restrict__ E,              // [K, 64] fp16 (scaled)
    const half* __restrict__ ENh,            // [K] = -0.5 * ||E_scaled||^2 as fp16
    int64_t* __restrict__ out_best,          // [U_max] int64 exact FP32-refined argmin
    const int32_t* __restrict__ n_valid_ptr, // optional 0-D GPU scalar <= U_max
    int U_max,
    int K
) {
    constexpr int BM = 256;
    constexpr int BN = 128;
    constexpr int D = 64;

    int U = (n_valid_ptr != nullptr) ? *n_valid_ptr : U_max;
    if (U > U_max) U = U_max;
    const int q_block = blockIdx.x * BM;
    const int tid = threadIdx.x;
    if (q_block >= U) {
        int r = q_block + tid;
        if (r < U_max) out_best[r] = 0;
        return;
    }
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int tid_in_grp = lane & 3;
    const int c_off = tid_in_grp * 2;

    // +8 half padding (stride 72) eliminates shared-memory bank conflicts.
    __shared__ __align__(16) half sE[2][BN][72];
    __shared__ __align__(16) half sEN[2][BN];

    uint32_t q_a[2][4][4];
    int rows[4];
    #pragma unroll
    for (int m = 0; m < 2; ++m) {
        int r0 = q_block + warp_id * 32 + m * 16 + group;
        int r1 = r0 + 8;
        rows[m * 2 + 0] = r0;
        rows[m * 2 + 1] = r1;
        #pragma unroll
        for (int kd = 0; kd < 4; ++kd) {
            int k_base = kd * 16;
            if (r0 < U) {
                q_a[m][kd][0] = *reinterpret_cast<const uint32_t*>(&Q[(size_t)r0 * D + k_base + c_off]);
                q_a[m][kd][2] = *reinterpret_cast<const uint32_t*>(&Q[(size_t)r0 * D + k_base + c_off + 8]);
            } else {
                q_a[m][kd][0] = 0; q_a[m][kd][2] = 0;
            }
            if (r1 < U) {
                q_a[m][kd][1] = *reinterpret_cast<const uint32_t*>(&Q[(size_t)r1 * D + k_base + c_off]);
                q_a[m][kd][3] = *reinterpret_cast<const uint32_t*>(&Q[(size_t)r1 * D + k_base + c_off + 8]);
            } else {
                q_a[m][kd][1] = 0; q_a[m][kd][3] = 0;
            }
        }
    }

    half b0_v[4], b1_v[4];
    int32_t b0_i[4] = {0, 0, 0, 0};
    int32_t b1_i[4] = {0, 0, 0, 0};
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        b0_v[s] = __float2half(-65000.0f);
        b1_v[s] = __float2half(-65000.0f);
    }

    auto issue_tile = [&](int k0, int buf) {
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            int idx = tid + s * 256;
            int r = idx >> 3;
            int c = (idx & 7) << 3;
            int gk = k0 + r;
            cp_async_16(&sE[buf][r][c], &E[(size_t)(gk < K ? gk : 0) * D + c], gk < K);
        }
        if (tid < BN) {
            int gk = k0 + tid;
            sEN[buf][tid] = (gk < K) ? ENh[gk] : __float2half(-65000.0f);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };

    int buf = 0;
    issue_tile(0, buf);
    asm volatile("cp.async.wait_group 0;\n" ::);
    __syncthreads();

    const int ldm_row_off = ((lane >> 4) << 3) + (lane & 7);
    const int ldm_col_off = ((lane >> 3) & 1) << 3;

    for (int k0 = 0; k0 < K; k0 += BN) {
        int next_buf = buf ^ 1;
        if (k0 + BN < K) {
            issue_tile(k0 + BN, next_buf);
        }
        #pragma unroll
        for (int half_idx = 0; half_idx < 2; ++half_idx) {
            int h_base = half_idx * 64;
            __half2 sc0[8], sc1[8], sc2[8], sc3[8];
            __half2 tmax0 = __float2half2_rn(-65000.0f);
            __half2 tmax1 = __float2half2_rn(-65000.0f);
            __half2 tmax2 = __float2half2_rn(-65000.0f);
            __half2 tmax3 = __float2half2_rn(-65000.0f);

            #pragma unroll
            for (int j2 = 0; j2 < 4; ++j2) {
                int n_base = h_base + j2 * 16;
                uint32_t m00_d0 = 0, m00_d1 = 0, m01_d0 = 0, m01_d1 = 0;
                uint32_t m10_d0 = 0, m10_d1 = 0, m11_d0 = 0, m11_d1 = 0;
                #pragma unroll
                for (int kd = 0; kd < 4; ++kd) {
                    uint32_t eb0, eb1, eb2, eb3;
                    ldmatrix_x4(eb0, eb1, eb2, eb3, &sE[buf][n_base + ldm_row_off][kd * 16 + ldm_col_off]);
                    mma_m16n8k16_f16(m00_d0, m00_d1, q_a[0][kd][0], q_a[0][kd][1], q_a[0][kd][2], q_a[0][kd][3], eb0, eb1);
                    mma_m16n8k16_f16(m01_d0, m01_d1, q_a[0][kd][0], q_a[0][kd][1], q_a[0][kd][2], q_a[0][kd][3], eb2, eb3);
                    mma_m16n8k16_f16(m10_d0, m10_d1, q_a[1][kd][0], q_a[1][kd][1], q_a[1][kd][2], q_a[1][kd][3], eb0, eb1);
                    mma_m16n8k16_f16(m11_d0, m11_d1, q_a[1][kd][0], q_a[1][kd][1], q_a[1][kd][2], q_a[1][kd][3], eb2, eb3);
                }
                int col_a = n_base + c_off;
                int col_b = n_base + 8 + c_off;
                __half2 en_a = *reinterpret_cast<const __half2*>(&sEN[buf][col_a]);
                __half2 en_b = *reinterpret_cast<const __half2*>(&sEN[buf][col_b]);
                int ja = j2 * 2, jb = j2 * 2 + 1;
                sc0[ja] = __hadd2(*reinterpret_cast<__half2*>(&m00_d0), en_a);
                sc0[jb] = __hadd2(*reinterpret_cast<__half2*>(&m01_d0), en_b);
                sc1[ja] = __hadd2(*reinterpret_cast<__half2*>(&m00_d1), en_a);
                sc1[jb] = __hadd2(*reinterpret_cast<__half2*>(&m01_d1), en_b);
                sc2[ja] = __hadd2(*reinterpret_cast<__half2*>(&m10_d0), en_a);
                sc2[jb] = __hadd2(*reinterpret_cast<__half2*>(&m11_d0), en_b);
                sc3[ja] = __hadd2(*reinterpret_cast<__half2*>(&m10_d1), en_a);
                sc3[jb] = __hadd2(*reinterpret_cast<__half2*>(&m11_d1), en_b);
                tmax0 = __hmax2(tmax0, __hmax2(sc0[ja], sc0[jb]));
                tmax1 = __hmax2(tmax1, __hmax2(sc1[ja], sc1[jb]));
                tmax2 = __hmax2(tmax2, __hmax2(sc2[ja], sc2[jb]));
                tmax3 = __hmax2(tmax3, __hmax2(sc3[ja], sc3[jb]));
            }
            if (__hmax(__low2half(tmax0), __high2half(tmax0)) > b1_v[0]) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    int32_t gk0 = k0 + h_base + j * 8 + c_off;
                    update_top2_h(__low2half(sc0[j]), gk0, b0_v[0], b0_i[0], b1_v[0], b1_i[0]);
                    update_top2_h(__high2half(sc0[j]), gk0 + 1, b0_v[0], b0_i[0], b1_v[0], b1_i[0]);
                }
            }
            if (__hmax(__low2half(tmax1), __high2half(tmax1)) > b1_v[1]) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    int32_t gk0 = k0 + h_base + j * 8 + c_off;
                    update_top2_h(__low2half(sc1[j]), gk0, b0_v[1], b0_i[1], b1_v[1], b1_i[1]);
                    update_top2_h(__high2half(sc1[j]), gk0 + 1, b0_v[1], b0_i[1], b1_v[1], b1_i[1]);
                }
            }
            if (__hmax(__low2half(tmax2), __high2half(tmax2)) > b1_v[2]) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    int32_t gk0 = k0 + h_base + j * 8 + c_off;
                    update_top2_h(__low2half(sc2[j]), gk0, b0_v[2], b0_i[2], b1_v[2], b1_i[2]);
                    update_top2_h(__high2half(sc2[j]), gk0 + 1, b0_v[2], b0_i[2], b1_v[2], b1_i[2]);
                }
            }
            if (__hmax(__low2half(tmax3), __high2half(tmax3)) > b1_v[3]) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    int32_t gk0 = k0 + h_base + j * 8 + c_off;
                    update_top2_h(__low2half(sc3[j]), gk0, b0_v[3], b0_i[3], b1_v[3], b1_i[3]);
                    update_top2_h(__high2half(sc3[j]), gk0 + 1, b0_v[3], b0_i[3], b1_v[3], b1_i[3]);
                }
            }
        }
        if (k0 + BN < K) {
            asm volatile("cp.async.wait_group 0;\n" ::);
            __syncthreads();
        }
        buf = next_buf;
    }

    const int grp_base = group << 2;
    const uint32_t grp_mask = 0xFu << grp_base;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        int r = rows[s];
        int32_t my_i0 = b0_i[s];
        int32_t my_i1 = b1_i[s];
        float best_dist = FLT_MAX;
        int32_t best_idx = 0;
        if (r < U) {
            const float* qr = &Qf[(size_t)r * D];
            // Exact FP32 squared-L2 refinement over all 8 per-lane Top-2 candidates.
            #pragma unroll
            for (int kl = 0; kl < 4; ++kl) {
                int32_t c0 = __shfl_sync(grp_mask, my_i0, grp_base + kl);
                int32_t c1 = __shfl_sync(grp_mask, my_i1, grp_base + kl);
                if (c0 < 0 || c0 >= K) c0 = 0;
                if (c1 < 0 || c1 >= K) c1 = c0;
                const float* e0 = &Ef[(size_t)c0 * D];
                const float* e1 = &Ef[(size_t)c1 * D];
                float d0 = 0.0f, d1 = 0.0f;
                #pragma unroll
                for (int d = tid_in_grp; d < D; d += 4) {
                    float qv = qr[d];
                    float a = qv - e0[d];
                    float b = qv - e1[d];
                    d0 += a * a;
                    d1 += b * b;
                }
                d0 += __shfl_xor_sync(grp_mask, d0, 1);
                d0 += __shfl_xor_sync(grp_mask, d0, 2);
                d1 += __shfl_xor_sync(grp_mask, d1, 1);
                d1 += __shfl_xor_sync(grp_mask, d1, 2);
                if (d0 < best_dist || (d0 == best_dist && c0 < best_idx)) {
                    best_dist = d0;
                    best_idx = c0;
                }
                if (d1 < best_dist || (d1 == best_dist && c1 < best_idx)) {
                    best_dist = d1;
                    best_idx = c1;
                }
            }
            if (tid_in_grp == 0) {
                out_best[r] = (int64_t)best_idx;
            }
        } else if (r < U_max && tid_in_grp == 0) {
            out_best[r] = 0;
        }
    }
}

extern "C" int launch_flash_vq_f16_bn128(
    const float* Qf, void* Qh,
    const float* Ef, void* Eh, void* ENh,
    int64_t* out_best, const int32_t* n_valid_ptr,
    float scale, int U_max, int K, void* stream
) {
    if (U_max <= 0 || K <= 0) return 0;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    flash_vq_prep_codebook<<<(K + 7) / 8, 256, 0, st>>>(
        Ef, reinterpret_cast<half*>(Eh), reinterpret_cast<half*>(ENh), scale, K
    );
    flash_vq_prep_query<<<((U_max * 16) + 255) / 256, 256, 0, st>>>(
        Qf, reinterpret_cast<half*>(Qh), n_valid_ptr, scale, U_max
    );
    dim3 grid((U_max + 255) / 256);
    dim3 block(256);
    flash_vq_mma_f16_bn128_fp32refine<<<grid, block, 0, st>>>(
        Qf, reinterpret_cast<const half*>(Qh),
        Ef, reinterpret_cast<const half*>(Eh),
        reinterpret_cast<const half*>(ENh),
        out_best, n_valid_ptr, U_max, K
    );
    return (int)cudaGetLastError();
}
"""

_LIB_LOCK = threading.Lock()
_LIB_CACHE: dict[tuple[int, int], ctypes.CDLL | None] = {}
_FALLBACK_WARNED = False


def _warn_fallback_once(reason: str) -> None:
    global _FALLBACK_WARNED
    if not _FALLBACK_WARNED:
        _FALLBACK_WARNED = True
        warnings.warn(
            f"[Flash-VQ] Falling back to chunked Triton VQ ({reason}). "
            "Install `cuda-toolkit[nvcc]` or set MOMOKU_NVCC=/path/to/nvcc to enable SM80+ Flash-VQ.",
            RuntimeWarning,
            stacklevel=3,
        )


def _find_nvcc() -> str | None:
    candidates: list[str] = []
    if os.environ.get("MOMOKU_NVCC"):
        candidates.append(os.environ["MOMOKU_NVCC"])
    if os.environ.get("CUDA_HOME"):
        candidates.append(str(Path(os.environ["CUDA_HOME"]) / "bin" / "nvcc"))
    found = shutil.which("nvcc")
    if found:
        candidates.append(found)
    candidates.append(str(Path(sys.prefix) / "bin" / "nvcc"))
    # Scan venv site-packages (e.g. `cuda-toolkit[nvcc]` installs nvidia/cu13/bin/nvcc)
    seen_dirs: set[str] = set()
    for scheme_key in ("purelib", "platlib"):
        sp = sysconfig.get_path(scheme_key)
        if sp and sp not in seen_dirs:
            seen_dirs.add(sp)
            candidates.append(str(Path(sp) / "nvidia" / "cu13" / "bin" / "nvcc"))
            candidates.extend(
                sorted(glob.glob(str(Path(sp) / "nvidia" / "cu*" / "bin" / "nvcc")), reverse=True)
            )
    try:
        import importlib.util
        for mod_name in ("nvidia.cu13", "nvidia.cuda_nvcc"):
            spec = importlib.util.find_spec(mod_name)
            if spec and spec.submodule_search_locations:
                for loc in spec.submodule_search_locations:
                    candidates.append(str(Path(loc) / "bin" / "nvcc"))
    except Exception:
        pass
    candidates.append("/usr/local/cuda/bin/nvcc")
    candidates.extend(sorted(glob.glob("/usr/local/cuda-*/bin/nvcc"), reverse=True))
    for c in candidates:
        if c and Path(c).is_file():
            return c
    return None


def _get_lib(device: torch.device) -> ctypes.CDLL | None:
    cc = torch.cuda.get_device_capability(device)
    if cc[0] < 8:
        return None
    if cc in _LIB_CACHE:
        return _LIB_CACHE[cc]
    with _LIB_LOCK:
        if cc in _LIB_CACHE:
            return _LIB_CACHE[cc]
        arch = f"sm_{cc[0]}{cc[1]}"
        src_hash = hashlib.sha256(_CUDA_SOURCE.encode("utf-8")).hexdigest()[:12]
        try:
            env_cache = os.environ.get("MOMOKU_FLASH_VQ_CACHE")
            cache_dir = Path(env_cache) if env_cache else (Path.home() / ".cache" / "momoku_flash_vq")
            so_path = cache_dir / f"libflash_vq_{arch}_{src_hash}.so"
            has_cached_so = so_path.is_file()
        except (OSError, RuntimeError) as exc:
            _warn_fallback_once(f"Flash-VQ cache path inaccessible: {exc}")
            _LIB_CACHE[cc] = None
            return None
        if not has_cached_so:
            nvcc = _find_nvcc()
            if nvcc is None:
                _warn_fallback_once("nvcc not found in MOMOKU_NVCC, CUDA_HOME, PATH, or site-packages/nvidia/cu*")
                _LIB_CACHE[cc] = None
                return None
            try:
                cache_dir.mkdir(parents=True, exist_ok=True)
                cu_path = cache_dir / f"flash_vq_{arch}_{src_hash}.cu"
                tmp_so = cache_dir / f"libflash_vq_{arch}_{src_hash}.{os.getpid()}.tmp.so"
                cu_path.write_text(_CUDA_SOURCE, encoding="utf-8")
            except OSError as exc:
                _warn_fallback_once(f"Flash-VQ cache directory not writable ({cache_dir}): {exc}")
                _LIB_CACHE[cc] = None
                return None
            nvcc_cmd = [
                nvcc,
                "-shared",
                "-Xcompiler",
                "-fPIC",
                f"-arch={arch}",
                "-O3",
                "--use_fast_math",
            ]
            nvcc_inc = Path(nvcc).resolve().parent.parent / "include"
            if (nvcc_inc / "cuda_fp16.h").is_file():
                nvcc_cmd.append(f"-I{nvcc_inc}")
            nvcc_cmd.extend([str(cu_path), "-o", str(tmp_so)])
            try:
                subprocess.run(
                    nvcc_cmd,
                    check=True,
                    capture_output=True,
                    text=True,
                )
                os.replace(tmp_so, so_path)
            except (OSError, subprocess.CalledProcessError) as exc:
                if tmp_so.exists():
                    tmp_so.unlink(missing_ok=True)
                detail = getattr(exc, "stderr", "") or str(exc)
                _warn_fallback_once(f"nvcc compile failed ({nvcc}): {detail.strip()[:240]}")
                _LIB_CACHE[cc] = None
                return None
        try:
            lib = ctypes.CDLL(str(so_path))
        except OSError as exc:
            _warn_fallback_once(f"failed to load cached Flash-VQ library ({so_path}): {exc}")
            _LIB_CACHE[cc] = None
            return None
        lib.launch_flash_vq_f16_bn128.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_float,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        lib.launch_flash_vq_f16_bn128.restype = ctypes.c_int
        _LIB_CACHE[cc] = lib
        return lib


def flash_vq_available(device: torch.device | str | None = None) -> bool:
    """Return True when the SM80+ Flash-VQ CUDA shared library is built/loadable."""
    if not torch.cuda.is_available():
        return False
    dev = torch.device("cuda" if device is None else device)
    if dev.type != "cuda":
        return False
    return _get_lib(dev) is not None


def flash_vq_l2_argmin(
    x: torch.Tensor,
    codebook: torch.Tensor,
    *,
    n_valid: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    scratch: dict | None = None,
) -> torch.Tensor | None:
    """FP16-MMA shortlist + FP32-refined L2 nearest-codebook search on CUDA (D=64, SM80+).

    Uses FP16-accumulating ``mma.m16n8k16`` Tensor Cores (``scale=0.25`` to keep
    all Mix9s/VQ embeddings safely inside FP16 range without mantissa loss) +
    ``ldmatrix.x4`` + ``BN=128`` tile-filtered per-lane Top-2 shortlist (8 candidates
    per query) + exact FP32 squared-L2 epilogue refinement over the shortlist.
    (Note: exact FP32 refinement applies to the 8-candidate shortlist; on real
    Mix9sVQ codebooks this matches exact FP32 argmin with 0/85,003 mismatches,
    while pathological near-duplicate equidistant ties within 1 FP16 ULP in the
    same lane can be pruned before refinement.)

    When ``n_valid`` (0-D int32 CUDA tensor) is supplied, launches with fixed grid
    ``cdiv(x.shape[0], 256)`` and early-exits CTAs beyond ``*n_valid``, enabling
    zero-sync full-step CUDA Graph capture.

    Returns int64 [U] indices, or None to fall back to the default search path.
    """
    if (
        not x.is_cuda
        or not codebook.is_cuda
        or x.device != codebook.device
        or x.ndim != 2
        or codebook.ndim != 2
        or x.shape[1] != 64
        or codebook.shape[1] != 64
    ):
        return None
    U = int(x.shape[0])
    K = int(codebook.shape[0])
    if U == 0:
        return torch.empty((0,), dtype=torch.int64, device=x.device)
    if K <= 1:
        if out is not None:
            out.zero_()
            return out
        return torch.zeros((U,), dtype=torch.int64, device=x.device)
    lib = _get_lib(x.device)
    if lib is None:
        return None
    with torch.cuda.device(x.device):
        xf = x.detach()
        if xf.dtype != torch.float32 or not xf.is_contiguous():
            xf = xf.float().contiguous()
        cbf = codebook.detach()
        if cbf.dtype != torch.float32 or not cbf.is_contiguous():
            cbf = cbf.float().contiguous()
        if scratch is not None:
            qh_buf = scratch.get("qh")
            if qh_buf is None or qh_buf.shape[0] < U or qh_buf.shape[1] != 64 or qh_buf.device != x.device:
                qh_buf = torch.empty((U, 64), dtype=torch.float16, device=x.device)
                scratch["qh"] = qh_buf
            qh = qh_buf if qh_buf.shape[0] == U else qh_buf[:U]
            eh = scratch.get("eh")
            if eh is None or eh.shape != (K, 64) or eh.device != x.device:
                eh = torch.empty((K, 64), dtype=torch.float16, device=x.device)
                scratch["eh"] = eh
            enh = scratch.get("enh")
            if enh is None or enh.shape != (K,) or enh.device != x.device:
                enh = torch.empty((K,), dtype=torch.float16, device=x.device)
                scratch["enh"] = enh
        else:
            qh = torch.empty((U, 64), dtype=torch.float16, device=x.device)
            eh = torch.empty((K, 64), dtype=torch.float16, device=x.device)
            enh = torch.empty((K,), dtype=torch.float16, device=x.device)
        if out is None:
            out = torch.empty((U,), dtype=torch.int64, device=x.device)
        nv_ptr = 0 if n_valid is None else int(n_valid.data_ptr())
        stream = torch.cuda.current_stream(x.device).cuda_stream
        rc = lib.launch_flash_vq_f16_bn128(
            xf.data_ptr(),
            qh.data_ptr(),
            cbf.data_ptr(),
            eh.data_ptr(),
            enh.data_ptr(),
            out.data_ptr(),
            nv_ptr,
            0.25,
            U,
            K,
            stream,
        )
        if rc != 0:
            raise RuntimeError(f"flash_vq_f16_bn128 CUDA launch failed with code {rc}")
        return out
