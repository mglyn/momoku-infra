"""GPU-resident (with pinned-staging RAM fallback) compact KataGo NPZ dataset for 15x15 Freestyle.

Eliminates Python GIL contention, per-step zlib decompression, CPU ``np.unpackbits``,
CPU D4 symmetry transforms, and per-step H2D PCIe traffic by storing the entire dataset
in lossless compact form (521 B/row: 6.26 GiB for 12.89M rows) and fusing gather,
bit-unpacking, per-sample random D4 symmetry, and policy normalization into a single
~0.07 ms Triton kernel on GPU.

Supports exact deterministic checkpoint continuation (``--resume``) via ``BaseTrainer``'s
``file_stream_v1`` cursor protocol (``_GpuTensorResumeStream`` + ``BatchEnvelope``).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
import threading
import time

import numpy as np
import torch
from torch.utils.data.dataset import IterableDataset

from utils.data_utils import Rule, Symmetry
from . import DATASETS
from .core import DatasetCapabilities
from .stream import BatchEnvelope

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover - CPU-only environments
    triton = None
    tl = None
    _HAS_TRITON = False


def build_d4_perm_table(height: int, width: int, symmetry_type: str = "default") -> np.ndarray:
    """Build [num_syms, H*W] int32 gather table matching Symmetry.apply_to_array bit-for-bit."""
    syms = Symmetry.available_symmetries((height, width), symmetry_type)
    base = np.arange(height * width, dtype=np.int32).reshape(height, width)
    return np.stack([s.apply_to_array(base).reshape(-1) for s in syms], axis=0)


if _HAS_TRITON:

    @triton.jit
    def _gather_unpack_d4_kernel(
        board_packed_ptr,  # [N, 2, PACKED_BYTES] uint8
        policy_i16_ptr,    # [N, HW] int16
        idx_ptr,           # [B] int64
        sym_ptr,           # [B] int32
        sym_perm_ptr,      # [NUM_SYMS, HW] int32
        out_board_ptr,     # [B, 2, HW] int8
        out_policy_ptr,    # [B, HW] float32
        HAS_SYM: tl.constexpr,
        PACKED_BYTES: tl.constexpr,
        HW: tl.constexpr,
        HW_PAD: tl.constexpr,
    ):
        b = tl.program_id(0)
        row = tl.load(idx_ptr + b).to(tl.int64)
        cell = tl.arange(0, HW_PAD)
        m = cell < HW

        if HAS_SYM:
            sym = tl.load(sym_ptr + b).to(tl.int32)
            src_cell = tl.load(sym_perm_ptr + sym * HW + cell, mask=m, other=0)
        else:
            src_cell = cell

        byte_idx = src_cell >> 3
        bit_shift = 7 - (src_cell & 7)
        bp_base = row * (2 * PACKED_BYTES)
        b0 = tl.load(board_packed_ptr + bp_base + byte_idx, mask=m, other=0)
        b1 = tl.load(board_packed_ptr + bp_base + PACKED_BYTES + byte_idx, mask=m, other=0)
        v0 = ((b0 >> bit_shift) & 1).to(tl.int8)
        v1 = ((b1 >> bit_shift) & 1).to(tl.int8)
        ob_base = b.to(tl.int64) * (2 * HW)
        tl.store(out_board_ptr + ob_base + cell, v0, mask=m)
        tl.store(out_board_ptr + ob_base + HW + cell, v1, mask=m)

        p_raw = tl.load(policy_i16_ptr + row * HW + src_cell, mask=m, other=0).to(tl.float32)
        p_sum = tl.sum(tl.where(m, p_raw, 0.0), axis=0)
        p_norm = p_raw / (p_sum + 1e-9)
        tl.store(out_policy_ptr + b.to(tl.int64) * HW + cell, p_norm, mask=m)

    @triton.jit
    def _gather_unpack_d4_static_kernel(
        board_packed_ptr,  # [N, 2, PACKED_BYTES] uint8
        policy_i16_ptr,    # [N, HW] int16
        value_ptr,         # [N, 3] float32
        stm_ptr,           # [N, 1] int8
        policy_lse_ptr,    # [N] float32 (unused when HAS_POLICY_LSE=False)
        perm_ptr,          # [N] int64
        sym_all_ptr,       # [N] int32 (unused when HAS_SYM=False)
        sym_perm_ptr,      # [NUM_SYMS, HW] int32
        batch_offset_ptr,  # [1] int64 GPU scalar
        out_board_ptr,     # [B, 2, HW] int8
        out_policy_ptr,    # [B, HW] float32
        out_value_ptr,     # [B, 3] float32
        out_stm_ptr,       # [B, 1] float32
        out_policy_lse_ptr,# [B] float32 (unused when HAS_POLICY_LSE=False)
        BS: tl.constexpr,
        HAS_SYM: tl.constexpr,
        HAS_POLICY_LSE: tl.constexpr,
        PACKED_BYTES: tl.constexpr,
        HW: tl.constexpr,
        HW_PAD: tl.constexpr,
    ):
        b = tl.program_id(0)
        batch_off = tl.load(batch_offset_ptr).to(tl.int64)
        pos = batch_off * BS + b.to(tl.int64)
        row = tl.load(perm_ptr + pos).to(tl.int64)
        cell = tl.arange(0, HW_PAD)
        m = cell < HW

        if HAS_SYM:
            sym = tl.load(sym_all_ptr + pos).to(tl.int32)
            src_cell = tl.load(sym_perm_ptr + sym * HW + cell, mask=m, other=0)
        else:
            src_cell = cell

        byte_idx = src_cell >> 3
        bit_shift = 7 - (src_cell & 7)
        bp_base = row * (2 * PACKED_BYTES)
        b0 = tl.load(board_packed_ptr + bp_base + byte_idx, mask=m, other=0)
        b1 = tl.load(board_packed_ptr + bp_base + PACKED_BYTES + byte_idx, mask=m, other=0)
        v0 = ((b0 >> bit_shift) & 1).to(tl.int8)
        v1 = ((b1 >> bit_shift) & 1).to(tl.int8)
        ob_base = b.to(tl.int64) * (2 * HW)
        tl.store(out_board_ptr + ob_base + cell, v0, mask=m)
        tl.store(out_board_ptr + ob_base + HW + cell, v1, mask=m)

        p_raw = tl.load(policy_i16_ptr + row * HW + src_cell, mask=m, other=0).to(tl.float32)
        p_sum = tl.sum(tl.where(m, p_raw, 0.0), axis=0)
        p_norm = p_raw / (p_sum + 1e-9)
        tl.store(out_policy_ptr + b.to(tl.int64) * HW + cell, p_norm, mask=m)

        # Fuse value_target [3] and stm_input [1] gather into the same CTA (zero extra launches).
        v_lane = tl.arange(0, 4)
        v_mask = v_lane < 3
        v_vals = tl.load(value_ptr + row * 3 + v_lane, mask=v_mask, other=0.0)
        tl.store(out_value_ptr + b.to(tl.int64) * 3 + v_lane, v_vals, mask=v_mask)
        stm_val = tl.load(stm_ptr + row).to(tl.float32)
        tl.store(out_stm_ptr + b.to(tl.int64), stm_val)
        if HAS_POLICY_LSE:
            lse_val = tl.load(policy_lse_ptr + row).to(tl.float32)
            tl.store(out_policy_lse_ptr + b.to(tl.int64), lse_val)

    @triton.jit
    def _increment_i64_kernel(ptr):
        v = tl.load(ptr)
        tl.store(ptr, v + 1)


def _load_one_shard(
    path: str,
    *,
    boardsizes: frozenset[tuple[int, int]],
    value_td_level: int,
    expected_hw: int,
    expected_packed_bytes: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Read one KataGo .npz shard into compact lossless arrays with strict dtype/range checks."""
    with np.load(path) as data:
        packed = data["binaryInputNCHWPacked"]
        g_in = data["globalInputNC"]
        g_tgt = data["globalTargetsNC"]
        p_tgt = data["policyTargetsNCMove"]
        has_lse = "policyLseN" in data.files

        n, _, n_bytes = packed.shape
        if n == 0:
            return (
                np.empty((0, 2, expected_packed_bytes), dtype=np.uint8),
                np.empty((0, 1), dtype=np.int8),
                np.empty((0, 3), dtype=np.float32),
                np.empty((0, expected_hw), dtype=np.int16),
                np.empty((0,), dtype=np.float32) if has_lse else None,
            )
        bsize = int(round((n_bytes * 8) ** 0.5))
        if bsize * bsize != expected_hw or n_bytes != expected_packed_bytes:
            raise ValueError(
                f"Shard {path} has packed bytes={n_bytes} (board {bsize}x{bsize}), "
                f"expected {expected_packed_bytes} ({expected_hw} cells)"
            )

        # Verify board-size mask from channel 0 matches KatagoNumpyDataset filtering.
        mask_bits = np.unpackbits(packed[:, 0, :], axis=1, count=expected_hw, bitorder="big")
        mask_2d = mask_bits.reshape(n, bsize, bsize)
        bh = mask_2d[:, :, 0].sum(axis=1)
        bw = mask_2d[:, 0, :].sum(axis=1)
        if len(boardsizes) == 1:
            th, tw = next(iter(boardsizes))
            keep = (bh == th) & (bw == tw)
        else:
            keep = np.array([(int(h), int(w)) in boardsizes for h, w in zip(bh, bw)], dtype=bool)

        pol_lse_raw: np.ndarray | None = None
        if has_lse:
            pol_lse_raw = data["policyLseN"]
            if pol_lse_raw.ndim != 1 or int(pol_lse_raw.shape[0]) != n:
                raise ValueError(f"Shard {path} policyLseN has shape {pol_lse_raw.shape}, expected ({n},)")
            if not np.issubdtype(pol_lse_raw.dtype, np.floating):
                raise ValueError(f"Shard {path} policyLseN has non-floating dtype {pol_lse_raw.dtype}")
            if not np.all(np.isfinite(pol_lse_raw)):
                raise ValueError(f"Shard {path} policyLseN contains non-finite values")

        if not np.all(keep):
            packed = packed[keep]
            g_in = g_in[keep]
            g_tgt = g_tgt[keep]
            p_tgt = p_tgt[keep]
            if pol_lse_raw is not None:
                pol_lse_raw = pol_lse_raw[keep]

        board_packed = np.ascontiguousarray(packed[:, 1:3, :], dtype=np.uint8)
        if g_in.shape[1] == 1:
            stm_raw = g_in[:, [0]]
            if stm_raw.size > 0 and not np.all((stm_raw == -1) | (stm_raw == 0) | (stm_raw == 1)):
                raise ValueError(
                    f"Shard {path} globalInputNC[:, 0] contains values outside {{-1, 0, 1}}; "
                    "cannot store losslessly as int8 (use --dataset-type batched_katago_numpy)."
                )
            stm = np.ascontiguousarray(stm_raw.astype(np.int8))
        else:
            stm = np.ascontiguousarray(np.where(g_in[:, [5]] > 0, 1, -1).astype(np.int8))

        base = value_td_level * 4
        val = np.ascontiguousarray(g_tgt[:, base : base + 3], dtype=np.float32)

        if p_tgt.shape[2] != expected_hw + 1:
            raise ValueError(
                f"Shard {path} policyTargetsNCMove last dim={p_tgt.shape[2]}, expected {expected_hw + 1}"
            )
        pol_slice = p_tgt[:, 0, :expected_hw]
        if not np.issubdtype(pol_slice.dtype, np.integer):
            raise ValueError(
                f"Shard {path} policyTargetsNCMove has non-integer dtype {pol_slice.dtype}; "
                "gpu_katago_tensor requires integer quantized policy targets in [0, 32767] "
                "(use --dataset-type batched_katago_numpy for floating-point policy shards)."
            )
        if pol_slice.size > 0:
            p_min = int(pol_slice.min())
            p_max = int(pol_slice.max())
            if p_min < 0 or p_max > 32767:
                raise ValueError(
                    f"Shard {path} policyTargetsNCMove values [{p_min}, {p_max}] exceed int16 [0, 32767]; "
                    "refusing to silently overflow (use --dataset-type batched_katago_numpy)."
                )
        pol = np.ascontiguousarray(pol_slice, dtype=np.int16)
        pol_lse = np.ascontiguousarray(pol_lse_raw, dtype=np.float32) if pol_lse_raw is not None else None
        return board_packed, stm, val, pol, pol_lse


class _GpuTensorResumeStream:
    """Lightweight exact continuation cursor implementing BaseTrainer's file_stream_v1 contract."""

    def __init__(self, dataset: GpuKatagoTensorDataset) -> None:
        self._dataset = dataset
        self.capabilities = dataset.capabilities
        self.resume_unsupported_reason = None
        self._committed_epoch = 0
        self._committed_batch_offset = 0

    @property
    def committed_epoch(self) -> int:
        return self._committed_epoch

    @property
    def committed_batch_offset(self) -> int:
        return self._committed_batch_offset

    def signature_state(self) -> dict:
        ds = self._dataset
        file_identities = []
        for path in ds.file_list:
            ap = os.path.abspath(os.fspath(path))
            st = os.stat(ap)
            file_identities.append([ap, int(st.st_size), int(st.st_mtime_ns)])
        ctx = getattr(ds, "runtime_context", None)
        seed = 42 if ctx is None else int(ctx.seed)
        sig = {
            "kind": "gpu_katago_tensor_stream_v1",
            "files": file_identities,
            "num_rows": int(ds.num_rows),
            "batch_size": int(ds.batch_size),
            "board_size": [int(ds.board_h), int(ds.board_w)],
            "value_td_level": int(ds.value_td_level),
            "rule_index": ds.rule_index,
            "apply_symmetry": ds.apply_symmetry,
            "shuffle": bool(ds.shuffle),
            "drop_last": bool(ds.drop_last),
            "storage_tier": ds.storage_tier,
            "seed": seed,
        }
        # Only tag LSE-bearing streams so legacy checkpoints without policyLseN resume seamlessly.
        if ds.policy_lse is not None:
            sig["has_policy_lse"] = True
        return sig

    def state_dict(self) -> dict:
        return {
            "version": 1,
            "epoch": int(self._committed_epoch),
            "batch_offset": int(self._committed_batch_offset),
        }

    def load_state_dict(self, state: dict) -> None:
        if not isinstance(state, dict) or state.get("version") != 1:
            raise RuntimeError(f"Unsupported gpu_katago_tensor resume state: {state!r}")
        epoch = int(state["epoch"])
        batch_offset = int(state["batch_offset"])
        if epoch < 0 or batch_offset < 0 or batch_offset > len(self._dataset):
            raise RuntimeError(
                f"Invalid gpu_katago_tensor cursor (epoch={epoch}, batch_offset={batch_offset}, "
                f"batches_per_epoch={len(self._dataset)})"
            )
        self._committed_epoch = epoch
        self._committed_batch_offset = batch_offset
        self._dataset.set_resume_cursor(epoch, batch_offset)

    def prepare_commit(self, tokens) -> tuple[int, int]:
        if not tokens:
            return (self._committed_epoch, self._committed_batch_offset)
        last_epoch, next_batch_offset, total_batches = tokens[-1]
        if next_batch_offset >= total_batches:
            return (int(last_epoch) + 1, 0)
        return (int(last_epoch), int(next_batch_offset))

    def commit_prepared(self, prepared: tuple[int, int]) -> None:
        self._committed_epoch, self._committed_batch_offset = int(prepared[0]), int(prepared[1])


@DATASETS.register("gpu_katago_tensor")
class GpuKatagoTensorDataset(IterableDataset):
    """Lossless compact KataGo NPZ dataset resident in GPU VRAM (or staged from pageable host RAM).

    Yields ready-to-train batches directly on CUDA (zero DataLoader CPU threads,
    zero Python GIL contention, ~0.07 ms/batch via fused Triton unpack+D4 kernel)
    and supports exact ``--resume`` continuation via ``file_stream_v1``.
    """

    FILE_EXTS = [".npz"]
    YIELDS_BATCHES = True
    is_internal_shuffleable = True
    capabilities = DatasetCapabilities(
        yields_batches=True,
        resumable=True,
        deterministic=True,
        supports_batch_pipeline=False,
    )

    def __init__(
        self,
        file_list: list[str],
        boardsizes: set[tuple[int, int]],
        rules: set[str] | None = None,
        fixed_side_input: bool = False,
        fixed_board_size: None | tuple[int, int] = None,
        has_pass_move: bool = False,
        apply_symmetry: bool | str = False,
        shuffle: bool = False,
        value_td_level: int = 0,
        rule: str | None = None,
        batch_size: int = 4096,
        batch_pipelines=None,
        adaptive_pipeline=None,
        shuffle_window_size: int | None = None,
        vram_budget_gib: float | None = None,
        drop_last: bool = True,
        **_unused,
    ):
        super().__init__()
        if fixed_side_input or fixed_board_size is not None or has_pass_move:
            raise ValueError(
                "gpu_katago_tensor currently supports standard 15x15 side-to-move non-pass datasets "
                "(fixed_side_input=False, fixed_board_size=None, has_pass_move=False)"
            )
        if batch_pipelines:
            raise ValueError(
                "gpu_katago_tensor expects data_pipelines: {} (line encoding runs on GPU in LineTable)"
            )
        if len(boardsizes) != 1:
            raise ValueError(f"gpu_katago_tensor requires a single board size, got {sorted(boardsizes)}")
        self.board_h, self.board_w = next(iter(boardsizes))
        if self.board_h != self.board_w:
            raise ValueError(f"gpu_katago_tensor requires square boards, got {(self.board_h, self.board_w)}")
        self.hw = self.board_h * self.board_w
        self.packed_bytes = (self.hw + 7) // 8
        self.file_list = list(file_list)
        if not self.file_list:
            raise ValueError("gpu_katago_tensor requires at least one .npz shard")

        self.fixed_side_input = False
        self.apply_symmetry = apply_symmetry
        self.shuffle = bool(shuffle)
        self.value_td_level = int(value_td_level)
        self.rule_index = None if rule is None else Rule.from_string(rule).index
        self.batch_size = int(batch_size)
        self.drop_last = bool(drop_last)
        self._active_epoch = 0
        self._resume_batch_offset = 0
        self._emit_envelope = False
        self._lock = threading.Lock()

        t0 = time.perf_counter()
        n_workers = min(16, max(1, os.cpu_count() or 4), len(self.file_list))
        bs_set = frozenset(boardsizes)

        def _load(p: str):
            return _load_one_shard(
                p,
                boardsizes=bs_set,
                value_td_level=self.value_td_level,
                expected_hw=self.hw,
                expected_packed_bytes=self.packed_bytes,
            )

        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            chunks = list(pool.map(_load, self.file_list))

        total_rows = sum(c[0].shape[0] for c in chunks)
        if total_rows == 0:
            raise ValueError("gpu_katago_tensor loaded 0 matching rows")
        self.num_rows = total_rows

        lse_flags = [c[4] is not None for c in chunks if c[0].shape[0] > 0]
        if any(lse_flags) and not all(lse_flags):
            raise ValueError(
                "gpu_katago_tensor detected mixed shards: some shards contain policyLseN and others do not"
            )
        has_policy_lse = bool(lse_flags and all(lse_flags))

        board_np = np.empty((total_rows, 2, self.packed_bytes), dtype=np.uint8)
        stm_np = np.empty((total_rows, 1), dtype=np.int8)
        val_np = np.empty((total_rows, 3), dtype=np.float32)
        pol_np = np.empty((total_rows, self.hw), dtype=np.int16)
        lse_np = np.empty((total_rows,), dtype=np.float32) if has_policy_lse else None
        offset = 0
        for i in range(len(chunks)):
            bp, st, vt, pt, plse = chunks[i]
            chunks[i] = None  # release per-shard buffers progressively to curb peak RAM
            m = bp.shape[0]
            if m == 0:
                continue
            board_np[offset : offset + m] = bp
            stm_np[offset : offset + m] = st
            val_np[offset : offset + m] = vt
            pol_np[offset : offset + m] = pt
            if lse_np is not None:
                assert plse is not None
                lse_np[offset : offset + m] = plse
            offset += m
        del chunks

        total_bytes = (
            board_np.nbytes + stm_np.nbytes + val_np.nbytes + pol_np.nbytes
            + (lse_np.nbytes if lse_np is not None else 0)
        )
        total_gib = total_bytes / (1024.0 ** 3)

        # Tier 1: GPU VRAM resident (0 H2D, ~0.07 ms/batch).
        # Tier 2: Pageable host RAM + 3-slot pinned staging ring with per-slot CUDA events (~6.5 MB total).
        self.storage_tier = "cpu"
        self.device = torch.device("cpu")
        self.policy_lse: torch.Tensor | None = None
        self._pin_ring: list[tuple[torch.Tensor, ...]] | None = None
        self._pin_events: list[torch.cuda.Event] = []
        self._pin_event_recorded: list[bool] = []
        self._pin_slot = 0
        if torch.cuda.is_available():
            self.device = torch.device("cuda", torch.cuda.current_device())
            free_vram, _ = torch.cuda.mem_get_info(self.device)
            # Keep >= 10 GiB headroom for model, activations, Inductor graphs, and VQ.
            reserve_bytes = int(10.0 * (1024 ** 3))
            auto_budget = max(0, free_vram - reserve_bytes)
            budget = (
                int(float(vram_budget_gib) * (1024 ** 3))
                if vram_budget_gib is not None
                else auto_budget
            )
            if total_bytes <= budget:
                # Transfer and drop host arrays one by one to avoid 2x host RAM spikes.
                self.board_packed = torch.from_numpy(board_np).to(self.device)
                del board_np
                self.stm_input = torch.from_numpy(stm_np).to(self.device)
                del stm_np
                self.value_target = torch.from_numpy(val_np).to(self.device)
                del val_np
                self.policy_i16 = torch.from_numpy(pol_np).to(self.device)
                del pol_np
                if lse_np is not None:
                    self.policy_lse = torch.from_numpy(lse_np).to(self.device)
                    del lse_np
                self.storage_tier = "gpu_vram"
            else:
                # Keep full dataset in normal pageable CPU tensors (no 20+ GiB mlock);
                # gather into a 3-slot pinned ring buffer guarded by per-slot CUDA events
                # so CPU gather for step t+1 never overwrites an in-flight async H2D DMA.
                self.board_packed = torch.from_numpy(board_np)
                self.stm_input = torch.from_numpy(stm_np)
                self.value_target = torch.from_numpy(val_np)
                self.policy_i16 = torch.from_numpy(pol_np)
                if lse_np is not None:
                    self.policy_lse = torch.from_numpy(lse_np)
                num_slots = 3
                self._pin_ring = [
                    (
                        torch.empty((self.batch_size, 2, self.packed_bytes), dtype=torch.uint8, pin_memory=True),
                        torch.empty((self.batch_size, self.hw), dtype=torch.int16, pin_memory=True),
                        torch.empty((self.batch_size, 3), dtype=torch.float32, pin_memory=True),
                        torch.empty((self.batch_size, 1), dtype=torch.int8, pin_memory=True),
                        torch.empty((self.batch_size,), dtype=torch.int32, pin_memory=True),
                        torch.empty((self.batch_size,), dtype=torch.float32, pin_memory=True),
                    )
                    for _ in range(num_slots)
                ]
                with torch.cuda.device(self.device):
                    self._pin_events = [torch.cuda.Event(enable_timing=False) for _ in range(num_slots)]
                self._pin_event_recorded = [False] * num_slots
                self._pin_slot = 0
                self.storage_tier = "pinned_ram"
        else:
            self.board_packed = torch.from_numpy(board_np)
            self.stm_input = torch.from_numpy(stm_np)
            self.value_target = torch.from_numpy(val_np)
            self.policy_i16 = torch.from_numpy(pol_np)
            if lse_np is not None:
                self.policy_lse = torch.from_numpy(lse_np)

        sym_type = "default" if self.apply_symmetry is True else (self.apply_symmetry or "default")
        self._sym_perm_np = build_d4_perm_table(self.board_h, self.board_w, sym_type)
        self.num_symmetries = int(self._sym_perm_np.shape[0])
        self._sym_perm = torch.from_numpy(self._sym_perm_np).to(
            device=self.device, dtype=torch.int32
        )
        self._board_size_cache: dict[int, torch.Tensor] = {}
        self._rule_index_cache: dict[int, torch.Tensor] = {}
        self._is_real_cache: dict[int, np.ndarray] = {}

        elapsed = time.perf_counter() - t0
        print(
            f"[gpu_katago_tensor] Loaded {total_rows:,} rows from {len(self.file_list)} shards "
            f"({total_gib:.2f} GiB) into {self.storage_tier} in {elapsed:.2f}s "
            f"(BS={self.batch_size}, sym={self.apply_symmetry}, td={self.value_td_level})"
        )

    @property
    def is_fixed_side_input(self) -> bool:
        return self.fixed_side_input

    def _check_single_rank(self) -> None:
        ctx = getattr(self, "runtime_context", None)
        if ctx is None:
            return
        world_size = getattr(ctx, "world_size", None)
        if world_size is None:
            ident = getattr(ctx, "rank_local_identity", None)
            world_size = getattr(ident, "world_size", 1) if ident is not None else 1
        if int(world_size) > 1:
            raise ValueError(
                f"gpu_katago_tensor only supports single-GPU training (world_size=1, got {world_size}); "
                "use --dataset-type batched_katago_numpy for multi-rank DDP."
            )

    def _build_partitioned_stream(self) -> _GpuTensorResumeStream:
        self._check_single_rank()
        self._emit_envelope = True
        return _GpuTensorResumeStream(self)

    def set_epoch(self, epoch: int) -> None:
        with self._lock:
            self._active_epoch = int(epoch)
            self._resume_batch_offset = 0

    def set_resume_cursor(self, epoch: int, batch_offset: int) -> None:
        with self._lock:
            self._active_epoch = int(epoch)
            self._resume_batch_offset = int(batch_offset)

    def _get_static_meta(self, bs: int) -> tuple[torch.Tensor, torch.Tensor | None]:
        bs_t = self._board_size_cache.get(bs)
        if bs_t is None:
            bs_t = torch.tensor([self.board_h, self.board_w], dtype=torch.int64, device=self.device)
            bs_t = bs_t.unsqueeze(0).expand(bs, 2).contiguous()
            self._board_size_cache[bs] = bs_t
        ri_t = None
        if self.rule_index is not None:
            ri_t = self._rule_index_cache.get(bs)
            if ri_t is None:
                ri_t = torch.full((bs, 1), self.rule_index, dtype=torch.int64, device=self.device)
                self._rule_index_cache[bs] = ri_t
        return bs_t, ri_t

    def assemble_batch(
        self,
        idx: torch.Tensor,
        sym_ids: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Materialize one ready-to-train batch dict from row indices and optional D4 sym ids."""
        bs = int(idx.shape[0])
        has_sym = sym_ids is not None
        lse_out: torch.Tensor | None = None

        if self.storage_tier == "gpu_vram" and _HAS_TRITON:
            out_board = torch.empty((bs, 2, self.board_h, self.board_w), dtype=torch.int8, device=self.device)
            out_policy = torch.empty((bs, self.board_h, self.board_w), dtype=torch.float32, device=self.device)
            sym_arg = sym_ids if has_sym else self._sym_perm  # unused when HAS_SYM=False
            hw_pad = triton.next_power_of_2(self.hw)
            with torch.cuda.device(self.device):
                _gather_unpack_d4_kernel[(bs,)](
                    self.board_packed,
                    self.policy_i16,
                    idx,
                    sym_arg,
                    self._sym_perm,
                    out_board,
                    out_policy,
                    HAS_SYM=has_sym,
                    PACKED_BYTES=self.packed_bytes,
                    HW=self.hw,
                    HW_PAD=hw_pad,
                    num_warps=4,
                )
            val = self.value_target.index_select(0, idx)
            stm = self.stm_input.index_select(0, idx).to(torch.float32)
            if self.policy_lse is not None:
                lse_out = self.policy_lse.index_select(0, idx)
        elif self.storage_tier == "pinned_ram" and _HAS_TRITON:
            idx_cpu = idx.cpu() if idx.is_cuda else idx
            if self._pin_ring is not None and bs <= self._pin_ring[0][0].shape[0]:
                slot = self._pin_slot
                self._pin_slot = (slot + 1) % len(self._pin_ring)
                if self._pin_event_recorded[slot]:
                    # Wait only if the prior async H2D DMA from this ring slot is still in flight.
                    self._pin_events[slot].synchronize()
                pin_bp, pin_pol, pin_val, pin_stm, pin_sym, pin_lse = (t[:bs] for t in self._pin_ring[slot])
                torch.index_select(self.board_packed, 0, idx_cpu, out=pin_bp)
                torch.index_select(self.policy_i16, 0, idx_cpu, out=pin_pol)
                torch.index_select(self.value_target, 0, idx_cpu, out=pin_val)
                torch.index_select(self.stm_input, 0, idx_cpu, out=pin_stm)
                if self.policy_lse is not None:
                    torch.index_select(self.policy_lse, 0, idx_cpu, out=pin_lse)
                with torch.cuda.device(self.device):
                    bp_gpu = pin_bp.to(self.device, non_blocking=True)
                    pol_gpu = pin_pol.to(self.device, non_blocking=True)
                    val = pin_val.to(self.device, non_blocking=True)
                    stm = pin_stm.to(self.device, non_blocking=True).to(torch.float32)
                    if self.policy_lse is not None:
                        lse_out = pin_lse.to(self.device, non_blocking=True)
                    if has_sym:
                        if sym_ids.is_cuda:
                            sym_arg = sym_ids
                        else:
                            pin_sym.copy_(sym_ids)
                            sym_arg = pin_sym.to(self.device, non_blocking=True)
                    else:
                        sym_arg = self._sym_perm
                    self._pin_events[slot].record()
                    self._pin_event_recorded[slot] = True
            else:
                bp_gpu = self.board_packed.index_select(0, idx_cpu).to(self.device, non_blocking=True)
                pol_gpu = self.policy_i16.index_select(0, idx_cpu).to(self.device, non_blocking=True)
                val = self.value_target.index_select(0, idx_cpu).to(self.device, non_blocking=True)
                stm = self.stm_input.index_select(0, idx_cpu).to(self.device, non_blocking=True).to(torch.float32)
                if self.policy_lse is not None:
                    lse_out = self.policy_lse.index_select(0, idx_cpu).to(self.device, non_blocking=True)
                sym_arg = sym_ids.to(self.device, non_blocking=True) if has_sym else self._sym_perm
            local_idx = torch.arange(bs, device=self.device, dtype=torch.int64)
            out_board = torch.empty((bs, 2, self.board_h, self.board_w), dtype=torch.int8, device=self.device)
            out_policy = torch.empty((bs, self.board_h, self.board_w), dtype=torch.float32, device=self.device)
            hw_pad = triton.next_power_of_2(self.hw)
            with torch.cuda.device(self.device):
                _gather_unpack_d4_kernel[(bs,)](
                    bp_gpu,
                    pol_gpu,
                    local_idx,
                    sym_arg,
                    self._sym_perm,
                    out_board,
                    out_policy,
                    HAS_SYM=has_sym,
                    PACKED_BYTES=self.packed_bytes,
                    HW=self.hw,
                    HW_PAD=hw_pad,
                    num_warps=4,
                )
        else:
            # Pure CPU fallback (also used for unit tests without CUDA).
            idx_cpu = idx.cpu()
            bp = self.board_packed.index_select(0, idx_cpu).cpu().numpy()
            unpacked = np.unpackbits(bp, axis=2, count=self.hw, bitorder="big").astype(np.int8)
            pol_raw = self.policy_i16.index_select(0, idx_cpu).cpu().numpy().astype(np.float32)
            if has_sym:
                syms_np = sym_ids.cpu().numpy()
                gather = self._sym_perm_np[syms_np]  # [B, HW]
                rows_ar = np.arange(bs)[:, None]
                b0 = unpacked[rows_ar, 0, gather]
                b1 = unpacked[rows_ar, 1, gather]
                unpacked = np.stack([b0, b1], axis=1)
                pol_raw = pol_raw[rows_ar, gather]
            pol_norm = pol_raw / (pol_raw.sum(axis=1, keepdims=True) + 1e-9)
            out_board = torch.from_numpy(unpacked.reshape(bs, 2, self.board_h, self.board_w)).to(self.device)
            out_policy = torch.from_numpy(pol_norm.reshape(bs, self.board_h, self.board_w)).to(self.device)
            val = self.value_target.index_select(0, idx_cpu).to(self.device)
            stm = self.stm_input.index_select(0, idx_cpu).to(self.device, dtype=torch.float32)
            if self.policy_lse is not None:
                lse_out = self.policy_lse.index_select(0, idx_cpu).to(self.device)

        bs_t, ri_t = self._get_static_meta(bs)
        batch = {
            "board_size": bs_t,
            "board_input": out_board,
            "stm_input": stm,
            "value_target": val,
            "policy_target": out_policy,
        }
        if lse_out is not None:
            batch["policy_lse"] = lse_out
        if ri_t is not None:
            batch["rule_index"] = ri_t
        return batch

    def allocate_static_fullstep_buffers(
        self,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor | None, torch.Tensor]:
        """Allocate fixed-address GPU buffers for Full-Step CUDA Graph replay."""
        if self.storage_tier != "gpu_vram" or not _HAS_TRITON:
            raise RuntimeError("Static full-step GPU gather requires gpu_vram tier and Triton")
        bs = self.batch_size
        bs_t, ri_t = self._get_static_meta(bs)
        static_batch: dict[str, torch.Tensor] = {
            "board_size": bs_t,
            "board_input": torch.empty((bs, 2, self.board_h, self.board_w), dtype=torch.int8, device=self.device),
            "stm_input": torch.empty((bs, 1), dtype=torch.float32, device=self.device),
            "value_target": torch.empty((bs, 3), dtype=torch.float32, device=self.device),
            "policy_target": torch.empty((bs, self.board_h, self.board_w), dtype=torch.float32, device=self.device),
        }
        if self.policy_lse is not None:
            static_batch["policy_lse"] = torch.empty((bs,), dtype=torch.float32, device=self.device)
        if ri_t is not None:
            static_batch["rule_index"] = ri_t
        perm_buf = torch.empty((self.num_rows,), dtype=torch.int64, device=self.device)
        sym_buf = (
            torch.empty((self.num_rows,), dtype=torch.int32, device=self.device)
            if self.apply_symmetry
            else None
        )
        batch_offset_gpu = torch.zeros((), dtype=torch.int64, device=self.device)
        return static_batch, perm_buf, sym_buf, batch_offset_gpu

    def fill_static_epoch_buffers(
        self,
        epoch: int,
        perm_buf: torch.Tensor,
        sym_buf: torch.Tensor | None,
    ) -> None:
        """Populate fixed-address epoch shuffle/symmetry tensors bit-identically to ``__iter__``."""
        ctx = getattr(self, "runtime_context", None)
        root_seed = 42 if ctx is None else int(ctx.seed)
        gen = torch.Generator(device=self.device)
        gen.manual_seed((root_seed * 1_000_003 + int(epoch) * 97_531 + 17) & ((1 << 63) - 1))
        if self.shuffle:
            torch.randperm(self.num_rows, device=self.device, dtype=torch.int64, generator=gen, out=perm_buf)
        else:
            torch.arange(self.num_rows, device=self.device, dtype=torch.int64, out=perm_buf)
        if sym_buf is not None:
            torch.randint(
                0, self.num_symmetries, (self.num_rows,), device=self.device, dtype=torch.int32,
                generator=gen, out=sym_buf,
            )

    def gather_into_static_batch(
        self,
        static_batch: dict[str, torch.Tensor],
        perm_buf: torch.Tensor,
        sym_buf: torch.Tensor | None,
        batch_offset_gpu: torch.Tensor,
        *,
        advance_offset: bool = True,
    ) -> None:
        """Single-kernel GPU gather+unpack+D4 into fixed buffers (100% CUDA-Graph capturable)."""
        bs = self.batch_size
        has_sym = sym_buf is not None
        has_lse = self.policy_lse is not None
        sym_arg = sym_buf if has_sym else self._sym_perm
        lse_src_arg = self.policy_lse if has_lse else self.value_target
        lse_dst_arg = static_batch["policy_lse"] if has_lse else static_batch["stm_input"]
        hw_pad = triton.next_power_of_2(self.hw)
        with torch.cuda.device(self.device):
            _gather_unpack_d4_static_kernel[(bs,)](
                self.board_packed,
                self.policy_i16,
                self.value_target,
                self.stm_input,
                lse_src_arg,
                perm_buf,
                sym_arg,
                self._sym_perm,
                batch_offset_gpu,
                static_batch["board_input"],
                static_batch["policy_target"],
                static_batch["value_target"],
                static_batch["stm_input"],
                lse_dst_arg,
                BS=bs,
                HAS_SYM=has_sym,
                HAS_POLICY_LSE=has_lse,
                PACKED_BYTES=self.packed_bytes,
                HW=self.hw,
                HW_PAD=hw_pad,
                num_warps=4,
            )
            if advance_offset:
                _increment_i64_kernel[(1,)](batch_offset_gpu)

    def __len__(self) -> int:
        if self.drop_last:
            return self.num_rows // self.batch_size
        return (self.num_rows + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        self._check_single_rank()
        ctx = getattr(self, "runtime_context", None)
        root_seed = 42 if ctx is None else int(ctx.seed)
        with self._lock:
            epoch = self._active_epoch
            start_batch = self._resume_batch_offset
            self._active_epoch = epoch + 1
            self._resume_batch_offset = 0

        gen_dev = self.device if self.storage_tier == "gpu_vram" else torch.device("cpu")
        gen = torch.Generator(device=gen_dev)
        gen.manual_seed((root_seed * 1_000_003 + epoch * 97_531 + 17) & ((1 << 63) - 1))

        if self.shuffle:
            perm = torch.randperm(self.num_rows, device=gen_dev, dtype=torch.int64, generator=gen)
        else:
            perm = torch.arange(self.num_rows, device=gen_dev, dtype=torch.int64)

        sym_all = None
        if self.apply_symmetry:
            sym_all = torch.randint(
                0, self.num_symmetries, (self.num_rows,), device=gen_dev, dtype=torch.int32, generator=gen
            )

        bs = self.batch_size
        total_batches = len(self)
        for batch_idx in range(start_batch, total_batches):
            start = batch_idx * bs
            end = min(start + bs, self.num_rows)
            idx = perm[start:end]
            syms = sym_all[start:end] if sym_all is not None else None
            batch = self.assemble_batch(idx, syms)
            if self._emit_envelope:
                cur_bs = end - start
                is_real = self._is_real_cache.get(cur_bs)
                if is_real is None:
                    is_real = np.ones((cur_bs,), dtype=bool)
                    self._is_real_cache[cur_bs] = is_real
                yield BatchEnvelope(
                    data=batch,
                    token=(epoch, batch_idx + 1, total_batches),
                    is_real=is_real,
                    sample_keys=(),
                )
            else:
                yield batch
