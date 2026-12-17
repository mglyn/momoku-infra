"""GPU-resident (with pinned-RAM fallback) compact KataGo NPZ dataset for 15x15 Freestyle.

Eliminates Python GIL contention, per-step zlib decompression, CPU ``np.unpackbits``,
CPU D4 symmetry transforms, and per-step H2D PCIe traffic by storing the entire dataset
in lossless compact form (521 B/row: 6.26 GiB for 12.89M rows) and fusing gather,
bit-unpacking, per-sample random D4 symmetry, and policy normalization into a single
~0.04 ms Triton kernel on GPU.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
import threading
import time
from typing import Iterable

import numpy as np
import torch
from torch.utils.data.dataset import IterableDataset

from utils.data_utils import Rule, Symmetry
from . import DATASETS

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


def _load_one_shard(
    path: str,
    *,
    boardsizes: frozenset[tuple[int, int]],
    value_td_level: int,
    expected_hw: int,
    expected_packed_bytes: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Read one KataGo .npz shard into compact lossless arrays."""
    with np.load(path) as data:
        packed = data["binaryInputNCHWPacked"]
        g_in = data["globalInputNC"]
        g_tgt = data["globalTargetsNC"]
        p_tgt = data["policyTargetsNCMove"]

        n, _, n_bytes = packed.shape
        if n == 0:
            return (
                np.empty((0, 2, expected_packed_bytes), dtype=np.uint8),
                np.empty((0, 1), dtype=np.int8),
                np.empty((0, 3), dtype=np.float32),
                np.empty((0, expected_hw), dtype=np.int16),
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

        if not np.all(keep):
            packed = packed[keep]
            g_in = g_in[keep]
            g_tgt = g_tgt[keep]
            p_tgt = p_tgt[keep]

        board_packed = np.ascontiguousarray(packed[:, 1:3, :], dtype=np.uint8)
        if g_in.shape[1] == 1:
            stm = np.ascontiguousarray(g_in[:, [0]].astype(np.int8))
        else:
            stm = np.ascontiguousarray(np.where(g_in[:, [5]] > 0, 1, -1).astype(np.int8))

        base = value_td_level * 4
        val = np.ascontiguousarray(g_tgt[:, base : base + 3], dtype=np.float32)

        if p_tgt.shape[2] != expected_hw + 1:
            raise ValueError(
                f"Shard {path} policyTargetsNCMove last dim={p_tgt.shape[2]}, expected {expected_hw + 1}"
            )
        pol = np.ascontiguousarray(p_tgt[:, 0, :expected_hw], dtype=np.int16)
        return board_packed, stm, val, pol


@DATASETS.register("gpu_katago_tensor")
class GpuKatagoTensorDataset(IterableDataset):
    """Lossless compact KataGo NPZ dataset resident in GPU VRAM (or pinned host RAM).

    Yields ready-to-train batches directly on CUDA (zero DataLoader CPU threads,
    zero Python GIL contention, ~0.04 ms/batch via fused Triton unpack+D4 kernel).
    """

    FILE_EXTS = [".npz"]
    YIELDS_BATCHES = True
    is_internal_shuffleable = True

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

        board_np = np.empty((total_rows, 2, self.packed_bytes), dtype=np.uint8)
        stm_np = np.empty((total_rows, 1), dtype=np.int8)
        val_np = np.empty((total_rows, 3), dtype=np.float32)
        pol_np = np.empty((total_rows, self.hw), dtype=np.int16)
        offset = 0
        for bp, st, vt, pt in chunks:
            m = bp.shape[0]
            if m == 0:
                continue
            board_np[offset : offset + m] = bp
            stm_np[offset : offset + m] = st
            val_np[offset : offset + m] = vt
            pol_np[offset : offset + m] = pt
            offset += m
        del chunks

        total_bytes = board_np.nbytes + stm_np.nbytes + val_np.nbytes + pol_np.nbytes
        total_gib = total_bytes / (1024.0 ** 3)

        # Tier 1: GPU VRAM resident (0 H2D, ~0.04 ms/batch).
        # Tier 2: Pinned host RAM fallback if dataset exceeds available VRAM headroom.
        self.storage_tier = "cpu"
        self.device = torch.device("cpu")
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
                self.board_packed = torch.from_numpy(board_np).to(self.device)
                self.stm_input = torch.from_numpy(stm_np).to(self.device)
                self.value_target = torch.from_numpy(val_np).to(self.device)
                self.policy_i16 = torch.from_numpy(pol_np).to(self.device)
                self.storage_tier = "gpu_vram"
            else:
                self.board_packed = torch.from_numpy(board_np).pin_memory()
                self.stm_input = torch.from_numpy(stm_np).pin_memory()
                self.value_target = torch.from_numpy(val_np).pin_memory()
                self.policy_i16 = torch.from_numpy(pol_np).pin_memory()
                self.storage_tier = "pinned_ram"
        else:
            self.board_packed = torch.from_numpy(board_np)
            self.stm_input = torch.from_numpy(stm_np)
            self.value_target = torch.from_numpy(val_np)
            self.policy_i16 = torch.from_numpy(pol_np)

        sym_type = "default" if self.apply_symmetry is True else (self.apply_symmetry or "default")
        self._sym_perm_np = build_d4_perm_table(self.board_h, self.board_w, sym_type)
        self.num_symmetries = int(self._sym_perm_np.shape[0])
        self._sym_perm = torch.from_numpy(self._sym_perm_np).to(
            device=self.device, dtype=torch.int32
        )
        self._board_size_cache: dict[int, torch.Tensor] = {}
        self._rule_index_cache: dict[int, torch.Tensor] = {}

        elapsed = time.perf_counter() - t0
        print(
            f"[gpu_katago_tensor] Loaded {total_rows:,} rows from {len(self.file_list)} shards "
            f"({total_gib:.2f} GiB) into {self.storage_tier} in {elapsed:.2f}s "
            f"(BS={self.batch_size}, sym={self.apply_symmetry}, td={self.value_td_level})"
        )

    @property
    def is_fixed_side_input(self) -> bool:
        return self.fixed_side_input

    def set_epoch(self, epoch: int) -> None:
        self._active_epoch = int(epoch)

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
        elif self.storage_tier == "pinned_ram" and _HAS_TRITON:
            idx_cpu = idx.cpu() if idx.is_cuda else idx
            bp_gpu = self.board_packed.index_select(0, idx_cpu).to(self.device, non_blocking=True)
            pol_gpu = self.policy_i16.index_select(0, idx_cpu).to(self.device, non_blocking=True)
            val = self.value_target.index_select(0, idx_cpu).to(self.device, non_blocking=True)
            stm = self.stm_input.index_select(0, idx_cpu).to(self.device, non_blocking=True).to(torch.float32)
            local_idx = torch.arange(bs, device=self.device, dtype=torch.int64)
            out_board = torch.empty((bs, 2, self.board_h, self.board_w), dtype=torch.int8, device=self.device)
            out_policy = torch.empty((bs, self.board_h, self.board_w), dtype=torch.float32, device=self.device)
            sym_arg = sym_ids.to(self.device, non_blocking=True) if has_sym else self._sym_perm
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

        bs_t, ri_t = self._get_static_meta(bs)
        batch = {
            "board_size": bs_t,
            "board_input": out_board,
            "stm_input": stm,
            "value_target": val,
            "policy_target": out_policy,
        }
        if ri_t is not None:
            batch["rule_index"] = ri_t
        return batch

    def __len__(self) -> int:
        if self.drop_last:
            return self.num_rows // self.batch_size
        return (self.num_rows + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        ctx = getattr(self, "runtime_context", None)
        root_seed = 42 if ctx is None else int(ctx.seed)
        with self._lock:
            epoch = self._active_epoch
            self._active_epoch += 1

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
        limit = (self.num_rows // bs) * bs if self.drop_last else self.num_rows
        for start in range(0, limit, bs):
            end = min(start + bs, self.num_rows)
            idx = perm[start:end]
            syms = sym_all[start:end] if sym_all is not None else None
            yield self.assemble_batch(idx, syms)
