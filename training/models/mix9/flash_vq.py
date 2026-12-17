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

__device__ __forceinline__ void mma_m16n8k16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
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

__device__ __forceinline__ void update_top2(
    float v, int32_t idx, float& b0_v, int32_t& b0_i, float& b1_v, int32_t& b1_i
) {
    if (v > b0_v) {
        b1_v = b0_v; b1_i = b0_i;
        b0_v = v;    b0_i = idx;
    } else if (v > b1_v) {
        b1_v = v;    b1_i = idx;
    }
}

__global__ void __launch_bounds__(256, 2) flash_vq_mma_top2_bm256_fp32refine(
    const float* __restrict__ Qf,    // [U, 64] fp32
    const half* __restrict__ Q,      // [U, 64] fp16
    const float* __restrict__ Ef,    // [K, 64] fp32
    const half* __restrict__ E,      // [K, 64] fp16
    const float* __restrict__ EN,    // [K] = -0.5 * ||E||^2
    int64_t* __restrict__ out_best,  // [U] int64 exact FP32-refined argmin
    int U,
    int K
) {
    constexpr int BM = 256;
    constexpr int BN = 64;
    constexpr int D = 64;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int tid_in_grp = lane & 3;
    const int q_block = blockIdx.x * BM;

    // +8 half padding (stride 72) eliminates shared-memory bank conflicts.
    __shared__ __align__(16) half sE[2][BN][72];
    __shared__ float sEN[2][BN];

    uint32_t q_a[2][4][4];
    const int c_off = tid_in_grp * 2;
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

    float b0_v[4] = {-FLT_MAX, -FLT_MAX, -FLT_MAX, -FLT_MAX};
    float b1_v[4] = {-FLT_MAX, -FLT_MAX, -FLT_MAX, -FLT_MAX};
    int32_t b0_i[4] = {0, 0, 0, 0};
    int32_t b1_i[4] = {0, 0, 0, 0};

    auto issue_tile = [&](int k0, int buf) {
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            int idx = tid + s * 256;
            int r = idx >> 3;
            int c = (idx & 7) << 3;
            int gk = k0 + r;
            cp_async_16(&sE[buf][r][c], &E[(size_t)(gk < K ? gk : 0) * D + c], gk < K);
        }
        if (tid < BN) {
            int gk = k0 + tid;
            sEN[buf][tid] = (gk < K) ? EN[gk] : -1e30f;
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };

    int buf = 0;
    issue_tile(0, buf);
    asm volatile("cp.async.wait_group 0;\n" ::);
    __syncthreads();

    for (int k0 = 0; k0 < K; k0 += BN) {
        int next_buf = buf ^ 1;
        if (k0 + BN < K) {
            issue_tile(k0 + BN, next_buf);
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int n_base = j * 8;
            float m0_d0 = 0.0f, m0_d1 = 0.0f, m0_d2 = 0.0f, m0_d3 = 0.0f;
            float m1_d0 = 0.0f, m1_d1 = 0.0f, m1_d2 = 0.0f, m1_d3 = 0.0f;
            #pragma unroll
            for (int kd = 0; kd < 4; ++kd) {
                int k_base = kd * 16;
                uint32_t eb0 = *reinterpret_cast<const uint32_t*>(&sE[buf][n_base + group][k_base + c_off]);
                uint32_t eb1 = *reinterpret_cast<const uint32_t*>(&sE[buf][n_base + group][k_base + c_off + 8]);
                mma_m16n8k16(m0_d0, m0_d1, m0_d2, m0_d3, q_a[0][kd][0], q_a[0][kd][1], q_a[0][kd][2], q_a[0][kd][3], eb0, eb1);
                mma_m16n8k16(m1_d0, m1_d1, m1_d2, m1_d3, q_a[1][kd][0], q_a[1][kd][1], q_a[1][kd][2], q_a[1][kd][3], eb0, eb1);
            }
            int col0 = n_base + c_off;
            int col1 = col0 + 1;
            float en0 = sEN[buf][col0];
            float en1 = sEN[buf][col1];
            int32_t gk0 = k0 + col0;
            int32_t gk1 = k0 + col1;
            update_top2(m0_d0 + en0, gk0, b0_v[0], b0_i[0], b1_v[0], b1_i[0]);
            update_top2(m0_d2 + en0, gk0, b0_v[1], b0_i[1], b1_v[1], b1_i[1]);
            update_top2(m1_d0 + en0, gk0, b0_v[2], b0_i[2], b1_v[2], b1_i[2]);
            update_top2(m1_d2 + en0, gk0, b0_v[3], b0_i[3], b1_v[3], b1_i[3]);

            update_top2(m0_d1 + en1, gk1, b0_v[0], b0_i[0], b1_v[0], b1_i[0]);
            update_top2(m0_d3 + en1, gk1, b0_v[1], b0_i[1], b1_v[1], b1_i[1]);
            update_top2(m1_d1 + en1, gk1, b0_v[2], b0_i[2], b1_v[2], b1_i[2]);
            update_top2(m1_d3 + en1, gk1, b0_v[3], b0_i[3], b1_v[3], b1_i[3]);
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
            // All 4 lanes in grp_mask share identical r, keeping shuffles warp-convergent
            // under SM >= 70 independent thread scheduling even when U % 8 != 0.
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
        }
    }
}

extern "C" int launch_flash_vq_mma_bm256(
    const float* Qf, const void* Q,
    const float* Ef, const void* E, const float* EN,
    int64_t* out_best, int U, int K, void* stream
) {
    if (U <= 0 || K <= 0) return 0;
    dim3 grid((U + 255) / 256);
    dim3 block(256);
    flash_vq_mma_top2_bm256_fp32refine<<<grid, block, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        Qf, reinterpret_cast<const half*>(Q),
        Ef, reinterpret_cast<const half*>(E),
        EN, out_best, U, K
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
        nvcc = _find_nvcc()
        if nvcc is None:
            _warn_fallback_once("nvcc not found in MOMOKU_NVCC, CUDA_HOME, PATH, or site-packages/nvidia/cu*")
            _LIB_CACHE[cc] = None
            return None
        arch = f"sm_{cc[0]}{cc[1]}"
        src_hash = hashlib.sha256(_CUDA_SOURCE.encode("utf-8")).hexdigest()[:12]
        cache_dir = Path(os.environ.get("MOMOKU_FLASH_VQ_CACHE", Path.home() / ".cache" / "momoku_flash_vq"))
        cache_dir.mkdir(parents=True, exist_ok=True)
        so_path = cache_dir / f"libflash_vq_{arch}_{src_hash}.so"
        if not so_path.is_file():
            cu_path = cache_dir / f"flash_vq_{arch}_{src_hash}.cu"
            tmp_so = cache_dir / f"libflash_vq_{arch}_{src_hash}.{os.getpid()}.tmp.so"
            cu_path.write_text(_CUDA_SOURCE, encoding="utf-8")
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
        lib = ctypes.CDLL(str(so_path))
        lib.launch_flash_vq_mma_bm256.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        lib.launch_flash_vq_mma_bm256.restype = ctypes.c_int
        _LIB_CACHE[cc] = lib
        return lib


def flash_vq_l2_argmin(x: torch.Tensor, codebook: torch.Tensor) -> torch.Tensor | None:
    """Exact-FP32-refined L2 nearest-codebook search on CUDA (D=64, SM80+).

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
        return torch.zeros((U,), dtype=torch.int64, device=x.device)
    lib = _get_lib(x.device)
    if lib is None:
        return None
    with torch.cuda.device(x.device):
        xf = x.detach().float().contiguous()
        cbf = codebook.detach().float().contiguous()
        qh = xf.half()
        eh = cbf.half()
        en = (-0.5 * cbf.square().sum(dim=-1)).contiguous()
        out = torch.empty((U,), dtype=torch.int64, device=x.device)
        stream = torch.cuda.current_stream(x.device).cuda_stream
        rc = lib.launch_flash_vq_mma_bm256(
            xf.data_ptr(),
            qh.data_ptr(),
            cbf.data_ptr(),
            eh.data_ptr(),
            en.data_ptr(),
            out.data_ptr(),
            U,
            K,
            stream,
        )
        if rc != 0:
            raise RuntimeError(f"flash_vq_mma_bm256 CUDA launch failed with code {rc}")
        return out
