"""Full-Step CUDA Graph runner for single-GPU Mix9s / Mix9sVQ training.

Captures the ENTIRE training step — weight clipping, fused GPU data gather +
unpack + D4 symmetry, GPU 11-cell line encoding, zero-sync fixed-bucket sorted
unique, Inductor-compiled dual directional tower, (Stage 2) zero-sync masked
Flash-VQ + EMA codebook update, coalesced gather/scatter_mean4, Inductor-
compiled heads + supervised loss, backward, fused L2 grad-norm + MultiTensorAdamW
+ ModelEMA + zero_grad, metric accumulation, finite check, and cursor increment
— into ONE ``torch.cuda.CUDAGraph``.

Key guarantees:
  - Zero host-device synchronizations during chunked replay (only 1 lightweight
    finite/overflow check per chunk boundary).
  - Zero nested ``CUDAGraphTrees`` conflicts: inner subgraphs compile with
    ``mode="default"`` while the single outer ``torch.cuda.CUDAGraph`` owns
    graph replay.
  - Exact numerical parity: warmup/capture snapshots & restores model weights,
    EMA shadows, optimizer moments, and VQ codebook state so step 1 begins from
    the exact unmutated initial state.
  - Exact LR schedule parity for every PyTorch ``LRScheduler`` (``step``,
    ``cosine``, ``wsd``, ``constant``) and exact ``--resume`` continuation via
    ``_GpuTensorResumeStream``.
  - Disable cleanly at any time with ``MOMOKU_FULLSTEP_GRAPH=0``.
"""

from __future__ import annotations

import os
from typing import Any

import torch
from accelerate.utils.other import is_compiled_module

from dataset.gpu_katago_tensor import GpuKatagoTensorDataset
from model.mixnet import Mix9sNet
from model.mixnet_vq import Mix9sVQNet
from model.vq import VectorQuantize, _DEAD_CODE_SAFE_THRESHOLD_MULTIPLIER
from trainer.profiler import NULL_PROFILER
from utils.compile_utils import model_inductor_config
from utils.fused_adamw import MultiTensorAdamW, StaticFullStepOptimizerPlan
from utils.training_utils import apply_weight_clipping


def _fullstep_env_enabled() -> bool:
    val = os.environ.get("MOMOKU_FULLSTEP_GRAPH", "1").strip().lower()
    return val not in ("0", "false", "no", "off")


class FullStepGraphRunner:
    """Manages Full-Step CUDA Graph capture and chunked replay for ``BaseTrainer``."""

    MAX_CHUNK_STEPS = 256

    def __init__(self, trainer) -> None:
        self.trainer = trainer
        self.unwrapped_model = trainer._unwrap(trainer.model)
        self.dataset: GpuKatagoTensorDataset = trainer.train_dataset
        self.device = trainer.accelerator.device
        self.batch_size = int(trainer.batch_size)
        self.is_stage2 = isinstance(self.unwrapped_model, Mix9sVQNet)
        self.optimizer: MultiTensorAdamW = trainer._unwrap_optimizer(trainer.optimizers["main"])
        self.scheduler = trainer.schedulers.get("main")
        ema_models = getattr(trainer, "_ema_models", {})
        self.ema_model = next(iter(ema_models.values()), None)

        self._captured = False
        self._graph: torch.cuda.CUDAGraph | None = None
        self._tier_index = 0
        self._loaded_epoch: int | None = None

        # Static buffers allocated on first capture
        self._static_batch: dict[str, torch.Tensor] | None = None
        self._perm_buf: torch.Tensor | None = None
        self._sym_buf: torch.Tensor | None = None
        self._batch_offset_gpu: torch.Tensor | None = None
        self._fullstep_ctx: dict[str, Any] | None = None
        self._opt_plan: StaticFullStepOptimizerPlan | None = None
        self._compiled_fwd = None
        self._orig_rotate_to = None

        # Metric accumulation & validity buffers
        self._loss_keys: list[str] = []
        self._aux_keys: list[str] = []
        self._loss_sum_buf: torch.Tensor | None = None
        self._aux_sum_buf: torch.Tensor | None = None
        self._all_finite_buf: torch.Tensor | None = None
        self._overflow_buf: torch.Tensor | None = None
        self._cap1: int = 0
        self._cap2: int = 0
        self._vq_modules: list[tuple[VectorQuantize, int]] = []
        self._vq_graph_scratches: list[dict[str, torch.Tensor]] = []
        self.total_replays: int = 0
        # Prevent validate_step/test_step from launching Accelerate's reduce-overhead
        # CUDAGraphTrees wrapper, which conflicts with the outer FullStep CUDAGraph pool.
        trainer._fullstep_active = True

    @classmethod
    def is_eligible(cls, trainer) -> bool:
        """Return whether ``trainer`` satisfies all invariants for Full-Step CUDA Graph."""
        if not _fullstep_env_enabled():
            return False
        if not torch.cuda.is_available():
            return False
        acc = trainer.accelerator
        if acc.num_processes != 1 or acc.device.type != "cuda" or acc.scaler is not None:
            return False
        if trainer.gradient_accumulation_steps != 1:
            return False
        if trainer.profiler is not NULL_PROFILER:
            return False
        if trainer.clip_grad_value is not None:
            return False
        if getattr(trainer, "kd_model", None) is not None:
            return False
        if float(getattr(trainer, "l2sp_lambda", 0.0)) > 0.0:
            return False
        if len(trainer.models) != 1 or len(trainer.optimizers) != 1 or "main" not in trainer.optimizers:
            return False
        if not isinstance(trainer.train_dataset, GpuKatagoTensorDataset):
            return False
        ds = trainer.train_dataset
        if ds.storage_tier != "gpu_vram" or not ds.drop_last or len(ds) <= 0:
            return False
        if ds.board_h != 15 or ds.board_w != 15:
            return False
        if os.environ.get("MOMOKU_FUSE_LINES") != "1" or os.environ.get("MOMOKU_GRAPH_LINES") != "1":
            return False
        unwrapped = trainer._unwrap(trainer.model)
        if not isinstance(unwrapped, Mix9sNet):
            return False
        if type(unwrapped) not in (Mix9sNet, Mix9sVQNet):
            return False
        if unwrapped.input_type != "basicns":
            return False
        if isinstance(unwrapped, Mix9sVQNet):
            # Stage 2 zero-sync VQ requires Flash-VQ (D=64, single codebook, L2, no entropy reg)
            if os.environ.get("MOMOKU_FLASH_VQ") != "1":
                return False
            from training.models.mix9.flash_vq import flash_vq_available

            if not flash_vq_available(acc.device):
                acc.print(
                    "[FullStepGraph] Flash-VQ CUDA library unavailable on this host; "
                    "falling back to eager + chunked Triton VQ for Stage 2."
                )
                return False
            for layer in unwrapped.vq_layers:
                if layer.num_codebooks != 1:
                    return False
                for vq in layer.vq_modules:
                    if (
                        vq.use_cosine_sim
                        or vq.stochastic_sampling
                        or vq.entropy_reg_weight > 0
                        or vq.use_simvq
                        or vq.dim_feature != 64
                    ):
                        return False
        from training.models.mix9.line_table import GRAPH_BUCKETS_DUAL

        if int(trainer.batch_size) not in GRAPH_BUCKETS_DUAL:
            return False
        opt = trainer._unwrap_optimizer(trainer.optimizers["main"])
        if not isinstance(opt, MultiTensorAdamW):
            return False
        if trainer._parameters_for_grad_clip(list(trainer._all_trained_parameters())) != list(
            trainer._all_trained_parameters()
        ):
            return False
        # Require BF16 autocast (matching LineTable Inductor dual-tower guard)
        if getattr(acc, "mixed_precision", "no") != "bf16":
            return False
        if getattr(trainer, "_resume_stream", None) is None:
            return False
        from trainer.supervised import SupervisedTrainer

        if type(trainer) is not SupervisedTrainer:
            return False
        if not hasattr(trainer, "_train_forward"):
            return False
        # Require standard MultiTensorAdamW config (fp32 CUDA params, no amsgrad/maximize)
        for group in opt.param_groups:
            if group.get("amsgrad", False) or group.get("maximize", False):
                return False
            if not group.get("decoupled_weight_decay", True):
                return False
            for p in group["params"]:
                if not p.requires_grad:
                    continue
                if not (p.is_cuda and p.dtype == torch.float32 and p.is_contiguous()):
                    return False
        return True

    def max_steps_until_event(self, wsd_stop_iter: int | None) -> int:
        """Compute maximum chunk length before the next logging/val/save/stop boundary."""
        trainer = self.trainer
        cur = int(trainer.state.iteration)
        remaining = int(trainer.iterations) - cur
        if remaining <= 0:
            return 0
        if wsd_stop_iter is not None:
            remaining = min(remaining, max(0, int(wsd_stop_iter) - cur))
        if remaining <= 0:
            return 0

        def _until(interval: int | None) -> int:
            if interval is None or interval <= 0:
                return remaining
            rem = interval - (cur % interval)
            return rem if rem > 0 else interval

        limit = min(
            remaining,
            self.MAX_CHUNK_STEPS,
            _until(trainer.log_interval),
            _until(trainer.show_interval),
            _until(trainer.save_interval),
            _until(trainer.temp_save_interval),
            _until(trainer.state_save_interval),
        )
        if trainer.val_loader is not None:
            limit = min(limit, _until(trainer.val_interval))
        return max(0, int(limit))

    def is_ready(self) -> bool:
        """Return True once any Stage-2 VQ kmeans_init warmup has finished."""
        if not self.is_stage2:
            return True
        for layer in self.unwrapped_model.vq_layers:
            for vq in layer.vq_modules:
                if not vq.is_initialized():
                    return False
        return True

    def _refresh_vq_dead_code_bounds(self) -> tuple[int, bool]:
        """Check/refresh conservative VQ dead-code bounds without running a full step.

        Returns ``(min_safe_steps, needs_eager_step)``.
        """
        if not self.is_stage2:
            return self.MAX_CHUNK_STEPS, False
        min_safe = self.MAX_CHUNK_STEPS
        for vq, cap in self._vq_modules:
            if vq.threshold_ema_dead_code == 0:
                continue
            safe = vq.safe_steps_without_dead_code_check(cap)
            if safe == 0:
                # One tiny 2-scalar D2H read to check whether any code is actually near expiry.
                stats = torch.stack((vq.cluster_size.min(), vq.cluster_size.sum()))
                min_cluster, cluster_total = stats.tolist()
                limit = _DEAD_CODE_SAFE_THRESHOLD_MULTIPLIER * vq.threshold_ema_dead_code
                if cluster_total > 0 and (min_cluster * vq.codebook_size / cluster_total) >= limit:
                    vq._dead_code_min_cluster_lower_python = min_cluster * (1.0 - 1e-6)
                    vq._dead_code_total_upper_python = cluster_total * (1.0 + 1e-6)
                    safe = vq.safe_steps_without_dead_code_check(cap)
                if safe == 0:
                    return 0, True
            min_safe = min(min_safe, safe)
        return min_safe, False

    def _ensure_epoch_loaded(self, epoch: int, batch_offset: int) -> None:
        if self._loaded_epoch != epoch:
            self.dataset.fill_static_epoch_buffers(epoch, self._perm_buf, self._sym_buf)
            self._loaded_epoch = epoch
        self._batch_offset_gpu.fill_(int(batch_offset))

    def _snapshot_mutable_state(self) -> dict[str, Any]:
        """Clone all GPU state mutated during warmup/capture so step 1 starts unmutated."""
        params = [p.detach().clone() for p in self.unwrapped_model.parameters()]
        buffers = [b.detach().clone() for b in self.unwrapped_model.buffers()]
        opt_states = []
        for gm in self._opt_plan.groups_meta:
            for p in gm["params"]:
                st = self.optimizer.state[p]
                opt_states.append((p, st["step"], st["exp_avg"].clone(), st["exp_avg_sq"].clone()))
        ema_shadows = []
        if self.ema_model is not None:
            for shadows, _ in self.ema_model._groups:
                for s in shadows:
                    ema_shadows.append((s, s.clone()))
        return {
            "params": params,
            "buffers": buffers,
            "opt_states": opt_states,
            "ema_shadows": ema_shadows,
        }

    def _restore_mutable_state(self, snap: dict[str, Any]) -> None:
        with torch.no_grad():
            for p, saved in zip(self.unwrapped_model.parameters(), snap["params"]):
                p.copy_(saved)
            for b, saved in zip(self.unwrapped_model.buffers(), snap["buffers"]):
                b.copy_(saved)
            for p, step_val, ea, easq in snap["opt_states"]:
                st = self.optimizer.state[p]
                st["step"] = step_val
                st["exp_avg"].copy_(ea)
                st["exp_avg_sq"].copy_(easq)
            for s, saved in snap["ema_shadows"]:
                s.copy_(saved)
        self._opt_plan.zero_grads_inplace()

    def _build_and_capture(self, epoch: int, batch_offset: int) -> None:
        """Allocate static buffers, compile subgraphs in mode='default', warm up, and capture."""
        from training.models.mix9.line_table import GRAPH_BUCKETS_DUAL

        trainer = self.trainer
        # Ensure any prior async EMA update from eager warmup has settled
        trainer._wait_for_ema_before_optimizer()
        torch.cuda.synchronize(self.device)

        tiers = GRAPH_BUCKETS_DUAL[self.batch_size]
        cap1, cap2 = tiers[self._tier_index]
        self._cap1, self._cap2 = cap1, cap2

        table = self.unwrapped_model._get_line_table(self.device)
        n_half = self.batch_size * 2 * 15 * 15
        scratch1 = table.allocate_unique_scratch(cap1, n_half, self.device)
        scratch2 = table.allocate_unique_scratch(cap2, n_half, self.device)
        codes_buf = torch.empty((self.batch_size, 4, 15, 15), dtype=torch.int32, device=self.device)
        self._fullstep_ctx = {
            "cap1": cap1,
            "cap2": cap2,
            "scratch1": scratch1,
            "scratch2": scratch2,
            "codes_buf": codes_buf,
        }
        self._overflow_buf = torch.zeros((), dtype=torch.int32, device=self.device)

        if self._static_batch is None:
            (
                self._static_batch,
                self._perm_buf,
                self._sym_buf,
                self._batch_offset_gpu,
            ) = self.dataset.allocate_static_fullstep_buffers()

        if self._opt_plan is None:
            self._opt_plan = StaticFullStepOptimizerPlan(
                self.optimizer,
                max_grad_norm=trainer.clip_grad_norm,
                ema_model=self.ema_model,
            )

        if self.is_stage2:
            self._vq_modules = [
                (vq, cap1 if layer_idx == 0 else cap2)
                for layer_idx, layer in enumerate(self.unwrapped_model.vq_layers)
                for vq in layer.vq_modules
            ]
            # Compile rotation_trick with fixed static shape [CAP, 64] & mode='default'
            # ONLY while capturing the graph; always restore _orig_rotate_to afterward so
            # eager dead-code / validation steps with dynamic unique-line counts never hit
            # Dynamo's recompile_limit=8.
            if self._orig_rotate_to is None:
                self._orig_rotate_to = self.unwrapped_model._rotate_to
            from model.vq import rotate_to

            compiled_rotate_to = torch.compile(
                rotate_to, backend="inductor", mode="default", fullgraph=True, dynamic=False
            )
        else:
            compiled_rotate_to = None

        # Build mode='default' compiled forward+loss (no nested CUDAGraphTrees!)
        inductor_cfg = model_inductor_config(self.unwrapped_model)
        if inductor_cfg:
            opts = dict(inductor_cfg)
            opts["triton.cudagraphs"] = False
            self._compiled_fwd = torch.compile(
                trainer._train_forward, backend="inductor", options=opts
            )
        else:
            self._compiled_fwd = torch.compile(
                trainer._train_forward, backend="inductor", mode="default"
            )

        # Snapshot all mutable GPU state before running warmup + capture
        snap = self._snapshot_mutable_state()
        self._ensure_epoch_loaded(epoch, 0)
        dummy_lrs = [[float(g["lr"]) for g in self.optimizer.param_groups]]
        self._opt_plan.prepare_chunk_hparams(dummy_lrs)

        # Activate fullstep context on LineTable (and static _rotate_to during capture only)
        table._fullstep_ctx = self._fullstep_ctx
        self.unwrapped_model.train()
        if compiled_rotate_to is not None:
            self.unwrapped_model._rotate_to = compiled_rotate_to

        try:
            # Probe 1 step eagerly on capture_stream (triggers Inductor compile + discovers metric schema)
            capture_stream = torch.cuda.Stream(device=self.device)
            capture_stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(capture_stream):
                self._batch_offset_gpu.fill_(int(batch_offset))
                self._opt_plan.chunk_step_gpu.zero_()
                self._opt_plan.zero_grads_inplace()
                scratch1["overflow"].zero_()
                scratch2["overflow"].zero_()
                self.dataset.gather_into_static_batch(
                    self._static_batch, self._perm_buf, self._sym_buf, self._batch_offset_gpu, advance_offset=False
                )
                with trainer.accelerator.autocast():
                    probe_loss, probe_loss_dict, probe_aux_dict = self._compiled_fwd(self._static_batch, None)
            torch.cuda.current_stream(self.device).wait_stream(capture_stream)
            if (
                (int(scratch1["overflow"].item()) != 0 or int(scratch2["overflow"].item()) != 0)
                and self._tier_index + 1 < len(tiers)
            ):
                # Dataset (e.g. dense synthetic random boards) exceeds tight tier -> promote before capture!
                del probe_loss, probe_loss_dict, probe_aux_dict
                self._restore_mutable_state(snap)
                self._tier_index += 1
                self._build_and_capture(epoch, batch_offset)
                return
            norm_loss, loss_schema, loss_errs = trainer._normalize_train_metrics(probe_loss_dict, "loss")
            norm_aux, aux_schema, aux_errs = trainer._normalize_train_metrics(probe_aux_dict, "aux")
            if loss_errs or aux_errs:
                raise RuntimeError(f"FullStepGraph metric validation failed: {loss_errs + aux_errs}")
            if getattr(trainer, "_train_metric_schema", None) is None:
                trainer._train_metric_schema = loss_schema + aux_schema
            self._loss_keys = list(norm_loss.keys())
            self._aux_keys = list(norm_aux.keys())
            self._has_grad_norm_aux = trainer.clip_grad_norm is not None
            if self._has_grad_norm_aux and "grad_norm" not in self._aux_keys:
                self._aux_keys.append("grad_norm")

            self._loss_sum_buf = torch.zeros(len(self._loss_keys), dtype=torch.float32, device=self.device)
            self._aux_sum_buf = torch.zeros(len(self._aux_keys), dtype=torch.float32, device=self.device)
            self._all_finite_buf = torch.ones((), dtype=torch.bool, device=self.device)

            def _one_captured_step():
                if trainer._weight_clip_groups:
                    apply_weight_clipping(trainer._weight_clip_groups)
                self.dataset.gather_into_static_batch(
                    self._static_batch,
                    self._perm_buf,
                    self._sym_buf,
                    self._batch_offset_gpu,
                    advance_offset=True,
                )
                with trainer.accelerator.autocast():
                    loss, ldict, adict = self._compiled_fwd(self._static_batch, None)
                loss.backward()
                grad_norm = self._opt_plan.record_in_graph()

                # Accumulate scalar metrics & finite check in-graph (zero D2H sync)
                l_vals = [ldict[k].detach().float() for k in self._loss_keys]
                a_vals = [
                    (grad_norm.detach().float() if k == "grad_norm" else adict[k].detach().float())
                    for k in self._aux_keys
                ]
                if l_vals:
                    l_vec = torch.stack(l_vals)
                    self._loss_sum_buf.add_(l_vec)
                    self._all_finite_buf.logical_and_(torch.isfinite(l_vec).all())
                if a_vals:
                    a_vec = torch.stack(a_vals)
                    self._aux_sum_buf.add_(a_vec)
                    self._all_finite_buf.logical_and_(torch.isfinite(a_vec).all())
                self._all_finite_buf.logical_and_(torch.isfinite(loss.detach()))
                self._all_finite_buf.logical_and_(torch.isfinite(grad_norm.detach()))
                self._overflow_buf.bitwise_or_(scratch1["overflow"])
                self._overflow_buf.bitwise_or_(scratch2["overflow"])

            # Complete probe step backward + warmup on the dedicated capture stream
            with torch.cuda.stream(capture_stream):
                probe_loss.backward()
                self._opt_plan.zero_grads_inplace()
                del probe_loss, probe_loss_dict, probe_aux_dict
                for _ in range(3):
                    self._batch_offset_gpu.fill_(0)
                    self._opt_plan.chunk_step_gpu.zero_()
                    scratch1["overflow"].zero_()
                    scratch2["overflow"].zero_()
                    self._overflow_buf.zero_()
                    _one_captured_step()
            torch.cuda.current_stream(self.device).wait_stream(capture_stream)
            torch.cuda.synchronize(self.device)

            # Capture the entire step into ONE CUDA Graph
            self._batch_offset_gpu.fill_(0)
            self._opt_plan.chunk_step_gpu.zero_()
            scratch1["overflow"].zero_()
            scratch2["overflow"].zero_()
            self._overflow_buf.zero_()
            graph = torch.cuda.CUDAGraph()
            override_fn = getattr(torch.autograd.graph, "set_override_stale_capture_stream", None)
            warn_fn = getattr(torch.autograd.graph, "set_warn_on_accumulate_grad_stream_mismatch", None)
            if override_fn is not None:
                override_fn(True)
            if warn_fn is not None:
                warn_fn(False)
            try:
                with torch.cuda.graph(graph, stream=capture_stream):
                    _one_captured_step()
            finally:
                if override_fn is not None:
                    override_fn(False)
                if warn_fn is not None:
                    warn_fn(True)
            torch.cuda.synchronize(self.device)
            self._graph = graph
            self._captured = True
            if self.is_stage2:
                # Pin strong references to every fixed-bucket Flash-VQ scratch dict/tensor
                # referenced by the captured graph so eager/validation can never invalidate them.
                self._vq_graph_scratches = [
                    dict(getattr(vq, "_flash_vq_graph_scratch", {}))
                    for vq, _ in self._vq_modules
                ]
        finally:
            if self._orig_rotate_to is not None:
                self.unwrapped_model._rotate_to = self._orig_rotate_to

        # Restore exact pre-warmup state & set real starting data cursor!
        self._restore_mutable_state(snap)
        self._loss_sum_buf.zero_()
        self._aux_sum_buf.zero_()
        self._all_finite_buf.fill_(True)
        scratch1["overflow"].zero_()
        scratch2["overflow"].zero_()
        self._overflow_buf.zero_()
        self._ensure_epoch_loaded(epoch, batch_offset)
        torch.cuda.synchronize(self.device)

        trainer.accelerator.print(
            f"[FullStepGraph] Captured single-graph {'Stage 2 Mix9sVQ' if self.is_stage2 else 'Stage 1 Mix9s'} "
            f"(BS={self.batch_size}, buckets=({cap1}, {cap2}), ema={'on' if self.ema_model else 'off'}, "
            f"clip={trainer.clip_grad_norm})"
        )

    def pause_for_eager(self) -> None:
        """Detach fullstep context so validation, checkpointing, or eager steps run normally."""
        table = getattr(self.unwrapped_model, "_line_table", None)
        if table is not None:
            table._fullstep_ctx = None
        if self._orig_rotate_to is not None:
            self.unwrapped_model._rotate_to = self._orig_rotate_to
        if self._opt_plan is not None:
            self._opt_plan.zero_grads_inplace()
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def resume_from_eager(self) -> None:
        """Re-attach fullstep context and static grad buffers after validation or an eager step."""
        # Ensure any asynchronous eager EMA update has completed before graph replay mutates weights.
        self.trainer._wait_for_ema_before_optimizer()
        if getattr(self.trainer, "_ema_update_done", None) is not None:
            self.trainer._ema_update_done = None
        table = getattr(self.unwrapped_model, "_line_table", None)
        if table is not None and self._fullstep_ctx is not None:
            table._fullstep_ctx = self._fullstep_ctx
        if self._orig_rotate_to is not None:
            self.unwrapped_model._rotate_to = self._orig_rotate_to
        if self._opt_plan is not None:
            self._opt_plan.zero_grads_inplace()
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def run_chunk(
        self,
        max_steps: int,
        epoch: int,
        batch_offset: int,
    ) -> tuple[int, int, int, dict[str, torch.Tensor], dict[str, torch.Tensor], bool]:
        """Replay up to ``max_steps`` captured steps in a zero-sync GPU burst.

        Returns ``(steps_done, next_epoch, next_batch_offset, loss_sums, aux_sums, needs_eager_step)``.
        """
        batches_per_epoch = len(self.dataset)
        rem_in_epoch = batches_per_epoch - batch_offset
        if rem_in_epoch <= 0:
            epoch += 1
            batch_offset = 0
            rem_in_epoch = batches_per_epoch

        if not self._captured:
            self._build_and_capture(epoch, batch_offset)
        else:
            table = self.unwrapped_model._get_line_table(self.device)
            table._fullstep_ctx = self._fullstep_ctx

        min_safe_vq, needs_eager = self._refresh_vq_dead_code_bounds()
        if needs_eager:
            self.pause_for_eager()
            return 0, epoch, batch_offset, {}, {}, True

        k = min(int(max_steps), rem_in_epoch, self.MAX_CHUNK_STEPS, min_safe_vq)
        if k <= 0:
            return 0, epoch, batch_offset, {}, {}, False

        # Snapshot pre-chunk state ONLY if we're still on tier 0 and want safe overflow recovery?
        # Even simpler: check overflow_buf at chunk end; if overflow occurs on a weird dataset,
        # raise or promote to wide tier cleanly.
        self._ensure_epoch_loaded(epoch, batch_offset)

        # Precompute exact per-step LRs by stepping the real scheduler K times
        per_step_lrs: list[list[float]] = []
        step_count_opts = [self.optimizer]
        if self.scheduler is not None:
            for cand in (
                getattr(self.scheduler, "optimizer", None),
                getattr(getattr(self.scheduler, "scheduler", None), "optimizer", None),
            ):
                if cand is not None and all(cand is not o for o in step_count_opts):
                    step_count_opts.append(cand)
        for _ in range(k):
            per_step_lrs.append([float(g["lr"]) for g in self.optimizer.param_groups])
            for opt_obj in step_count_opts:
                opt_obj._step_count = getattr(opt_obj, "_step_count", 0) + 1
                opt_obj._opt_called = True
            if self.scheduler is not None:
                self.scheduler.step()
        self._opt_plan.prepare_chunk_hparams(per_step_lrs)

        # Reset per-chunk accumulators (zero D2H sync)
        self._loss_sum_buf.zero_()
        self._aux_sum_buf.zero_()
        self._all_finite_buf.fill_(True)

        # Wait on any pending asynchronous eager EMA event before mutating live weights in-graph.
        if getattr(self.trainer, "_ema_update_done", None) is not None:
            self.trainer._wait_for_ema_before_optimizer()
            self.trainer._ema_update_done = None

        # Tight zero-overhead replay loop!
        graph = self._graph
        for _ in range(k):
            graph.replay()
        self.total_replays += k

        # Commit host counters
        self._opt_plan.commit_host_steps(k)
        if self.is_stage2:
            for vq, cap in self._vq_modules:
                vq.advance_dead_code_bounds(k, cap)

        # Single lightweight chunk-boundary validity + overflow check (2 scalars)
        ok_finite = bool(self._all_finite_buf.item())
        overflowed = int(self._overflow_buf.item()) != 0
        if overflowed:
            self.trainer._known_divergent = True
            raise RuntimeError(
                f"FullStepGraph line-table bucket overflow ({self._cap1}, {self._cap2}) "
                "during chunk replay; rerun with MOMOKU_FULLSTEP_GRAPH=0."
            )
        if not ok_finite:
            self.trainer._known_divergent = True
            raise RuntimeError(
                "Training step validation failed: "
                f"iteration {self.trainer.state.iteration + k} rank 0 fullstep_graph: "
                "non-finite loss, metric, or gradient norm"
            )

        next_offset = batch_offset + k
        next_epoch = epoch
        if next_offset >= batches_per_epoch:
            next_epoch += 1
            next_offset = 0

        loss_sums = {key: self._loss_sum_buf[i].clone() for i, key in enumerate(self._loss_keys)}
        aux_sums = {key: self._aux_sum_buf[i].clone() for i, key in enumerate(self._aux_keys)}
        return k, next_epoch, next_offset, loss_sums, aux_sums, False
