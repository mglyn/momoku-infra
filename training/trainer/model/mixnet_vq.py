"""Vector-quantized MixNet variants and their line-feature dictionary."""

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from . import MODELS
from .mixnet import Mix9sNet, Mix10Net
from utils.quant_utils import fake_quant


LINE_LENGTH = 11
NUM_LINE_ENCODINGS = 442503


class LineFeatureVQMixin:
    """Shared line deduplication, quantization, and statistics for MixNet VQ models."""

    def _init_line_feature_vq(self, dim_feature, codebook_size, num_codebooks, **vq_kwargs):
        from .vq import ProductVectorQuantize, rotate_to

        self.codebook_size = codebook_size
        self.num_codebooks = num_codebooks
        self.vq_layers = nn.ModuleList(
            [
                ProductVectorQuantize(
                    codebook_size=codebook_size,
                    dim_feature=dim_feature,
                    num_codebooks=num_codebooks,
                    **vq_kwargs,
                )
                for _ in range(2)
            ]
        )
        # The VQ path itself has data-dependent unique-vector shapes and stays
        # eager, but its per-position rotation has a stable graph. Trainers
        # replace this eager reference through configure_compilation().
        self._rotate_to = rotate_to
        self._cached_positions = None
        self.register_buffer(
            "_vq_quantile_levels",
            torch.tensor([0.01, 0.1, 0.5, 0.9, 0.99]),
            persistent=False,
        )

    def configure_compilation(self, compile_fn):
        """Compile the rotation STE with a VQ-specific Dynamo policy."""
        from .vq import rotate_to

        # Inductor's max-autotune mode currently selects a slower forward and
        # backward kernel for the large [B*2*H*W, C] rotation workload. Keep
        # the configured backend, but use its default kernel policy here.
        self._rotate_to = compile_fn(
            rotate_to,
            mode="default",
            fullgraph=True,
            dynamic=True,
        )

    def _empty_vq_outputs(self, feature):
        return {}, {}

    @torch.compiler.disable
    def _owned_unique_mask(self, unique_ids, unique_real):
        if not dist.is_available() or not dist.is_initialized():
            return unique_real
        real_ids = unique_ids[unique_real]
        local_count = torch.tensor(
            [len(real_ids)], dtype=torch.long, device=unique_ids.device
        )
        counts = [
            torch.zeros_like(local_count) for _ in range(dist.get_world_size())
        ]
        dist.all_gather(counts, local_count)
        max_count = max(int(count.item()) for count in counts)
        if max_count == 0:
            return unique_real
        padded = unique_ids.new_zeros(max_count)
        if len(real_ids):
            padded[: len(real_ids)] = real_ids
        gathered = [torch.empty_like(padded) for _ in counts]
        dist.all_gather(gathered, padded)
        owned = unique_real.clone()
        for lower_rank in range(dist.get_rank()):
            count = int(counts[lower_rank].item())
            if count:
                owned &= ~torch.isin(
                    unique_ids, gathered[lower_rank][:count]
                )
        return owned

    @torch.compiler.disable
    def _quantize_line_feature(
        self, feature, line_encoding, vq_layer_idx, real_mask=None
    ):
        """
        Args:
            feature: [batch_size, num_directions, dim_feature, H, W].
            line_encoding: [batch_size, num_directions, H, W], dtype=int32.
        Returns:
            feature_vq: [batch_size, num_directions, dim_feature, H, W].
            info: A dict of quantization losses and aux outputs.
        """
        batch_size, num_directions, dim_feature, H, W = feature.shape
        feature = feature.permute(0, 1, 3, 4, 2).reshape(-1, dim_feature)  # [B*D*H*W, dim_feature]
        line_encoding = line_encoding.reshape(-1)  # [B*D*H*W]

        # remove duplicate line encoding and only keep the unique encodings
        line_encoding_unique, inverse_indices = torch.unique(
            line_encoding, sorted=True, return_inverse=True
        )  # [num_unique], [B*D*H*W]
        if real_mask is None:
            unique_real = None
        else:
            if real_mask.ndim != 1 or len(real_mask) != batch_size:
                raise ValueError(
                    "is_real must contain one flag per VQ evaluation row"
                )
            entry_real = (
                real_mask.bool()[:, None, None, None]
                .expand(batch_size, num_directions, H, W)
                .reshape(-1)
            )
            unique_real = torch.zeros(
                len(line_encoding_unique),
                dtype=torch.long,
                device=feature.device,
            )
            unique_real.scatter_reduce_(
                0,
                inverse_indices,
                entry_real.long(),
                reduce="amax",
                include_self=False,
            )
            unique_real = unique_real.bool()
            if not all(
                module._collect_eval_stats
                for module in self.vq_layers[vq_layer_idx].vq_modules
            ):
                unique_real.zero_()
            unique_real = self._owned_unique_mask(
                line_encoding_unique, unique_real
            )

        # get the first occurrence index of each unique line encoding
        # line_encoding_unique.shape == [num_unique]
        # inverse_indices.shape      == [N]   (N = batch_size*num_directions*H*W)
        N = inverse_indices.numel()
        if self._cached_positions is None or self._cached_positions.shape[0] != N:
            self._cached_positions = torch.arange(N, device=feature.device)

        # start with something larger than any real position
        first_occurrence_indices = torch.full_like(line_encoding_unique, fill_value=N, dtype=torch.long)

        # min-reduce the position for every unique id
        first_occurrence_indices.scatter_reduce_(
            0, inverse_indices, self._cached_positions, reduce="amin", include_self=False
        )

        # gather features based on the unique line encoding
        feature_per_line_encoding = feature[first_occurrence_indices]  # [num_unique, dim_feature]

        # quantize the features
        for module in self.vq_layers[vq_layer_idx].vq_modules:
            module.set_eval_entry_mask(unique_real)
        feature_per_line_encoding_vq, info, _ = self.vq_layers[vq_layer_idx](
            feature_per_line_encoding
        )

        # Gather quantized values back to all positions, but apply the
        # straight-through gradient at every occurrence. Mapping features are
        # a pure function of the 11-cell line encoding, so occurrences with
        # the same encoding are identical. This is gradient-equivalent for
        # mapping parameters and avoids the highly contended atomic scatter
        # produced by gather's backward into one representative occurrence.
        feature_vq_target = feature_per_line_encoding_vq[inverse_indices].detach()
        vq_module = self.vq_layers[vq_layer_idx].vq_modules[0]
        if vq_module.rotation_trick:
            feature_groups = feature.chunk(self.num_codebooks, dim=-1)
            target_groups = feature_vq_target.chunk(self.num_codebooks, dim=-1)
            feature_vq = torch.cat(
                [self._rotate_to(src, tgt) for src, tgt in zip(feature_groups, target_groups)],
                dim=-1,
            )
            if vq_module._exact_forward:
                feature_vq = feature_vq_target + (feature_vq - feature_vq.detach())
        elif vq_module._exact_forward:
            feature_vq = feature_vq_target + (feature - feature.detach())
        else:
            feature_vq = feature + (feature_vq_target - feature).detach()
        feature_vq = feature_vq.reshape(batch_size, num_directions, H, W, dim_feature)
        feature_vq = feature_vq.permute(0, 1, 4, 2, 3)  # [B, num_directions, dim_feature, H, W]

        return feature_vq, info

    @torch.compiler.disable
    def _quantize_unique_line_feature(
        self,
        feature_u,
        line_encoding_unique,
        inverse_indices,
        vq_layer_idx,
        real_mask,
        batch_size,
        num_directions,
        H,
        W,
        *,
        n_valid=None,
    ):
        """Quantize already-deduplicated line features without dense expand/re-unique round-trip."""
        if real_mask is None:
            unique_real = None
        else:
            if real_mask.ndim != 1 or len(real_mask) != batch_size:
                raise ValueError(
                    "is_real must contain one flag per VQ evaluation row"
                )
            entry_real = (
                real_mask.bool()[:, None, None, None]
                .expand(batch_size, num_directions, H, W)
                .reshape(-1)
            )
            unique_real = torch.zeros(
                len(line_encoding_unique),
                dtype=torch.long,
                device=feature_u.device,
            )
            unique_real.scatter_reduce_(
                0,
                inverse_indices,
                entry_real.long(),
                reduce="amax",
                include_self=False,
            )
            unique_real = unique_real.bool()
            if not all(
                module._collect_eval_stats
                for module in self.vq_layers[vq_layer_idx].vq_modules
            ):
                unique_real.zero_()
            unique_real = self._owned_unique_mask(line_encoding_unique, unique_real)

        vq_layer = self.vq_layers[vq_layer_idx]
        for module in vq_layer.vq_modules:
            module.set_eval_entry_mask(unique_real)
        if getattr(vq_layer, "_supports_apply_ste", False):
            feature_per_line_encoding_vq, info, _ = vq_layer(
                feature_u, apply_ste=False, n_valid=n_valid
            )
        else:
            feature_per_line_encoding_vq, info, _ = vq_layer(feature_u)

        # Apply the rotation-trick / STE directly on unique lines [U, C] (exact Jacobian
        # linearity matches dense [B*2*H*W, C] while cutting work ~26x and preserving
        # exact zero-norm target handling when feature_per_line_encoding_vq == 0).
        feature_vq_target = feature_per_line_encoding_vq.detach()
        vq_module = self.vq_layers[vq_layer_idx].vq_modules[0]
        if vq_module.rotation_trick:
            feature_groups = feature_u.chunk(self.num_codebooks, dim=-1)
            target_groups = feature_vq_target.chunk(self.num_codebooks, dim=-1)
            feature_vq = torch.cat(
                [self._rotate_to(src, tgt) for src, tgt in zip(feature_groups, target_groups)],
                dim=-1,
            )
            if vq_module._exact_forward:
                feature_vq = feature_vq_target + (feature_vq - feature_vq.detach())
        elif vq_module._exact_forward:
            feature_vq = feature_vq_target + (feature_u - feature_u.detach())
        else:
            feature_vq = feature_u + (feature_vq_target - feature_u).detach()
        return feature_vq, info

    def _build_vq_aux(self, feature, info_1, info_2):
        aux_losses, aux_outputs = (
            self._empty_vq_outputs(feature)
            if info_1 is None or info_2 is None
            else ({}, {})
        )
        if info_1 is not None and info_2 is not None:
            value = (info_1["loss"] + info_2["loss"]) / 2
            slots = []
            for layer_index, info in enumerate((info_1, info_2)):
                for codebook_index, stats in enumerate(info["loss_stats"]):
                    if stats is None:
                        continue
                    slots.append(
                        {
                            **stats,
                            "slot_id": (
                                f"layer{layer_index:02d}."
                                f"codebook{codebook_index:02d}"
                            ),
                            "slot_weight": 1.0 / (2 * self.num_codebooks),
                        }
                    )
            aux_losses = (
                {"vq": value}
                if self.training
                else {"vq": ("vq_loss", {"value": value, "slots": slots})}
            )
            cluster_size = torch.cat(
                [
                    self.vq_layers[0].normalized_cluster_size,
                    self.vq_layers[1].normalized_cluster_size,
                ]
            )
            cluster_size_quantiles = torch.quantile(
                cluster_size,
                q=self._vq_quantile_levels,
            )
            aux_outputs = {
                "vq_perplexity": (info_1["perplexity"] + info_2["perplexity"]) / 2,
                "vq_normed_perplexity": (
                    info_1["normalized_perplexity"] + info_2["normalized_perplexity"]
                )
                / 2,
                "vq_cluster_size_q01": cluster_size_quantiles[0],
                "vq_cluster_size_q10": cluster_size_quantiles[1],
                "vq_cluster_size_q50": cluster_size_quantiles[2],
                "vq_cluster_size_q90": cluster_size_quantiles[3],
                "vq_cluster_size_q99": cluster_size_quantiles[4],
                "vq_num_expired_codes": (
                    info_1["num_expired_codes"] + info_2["num_expired_codes"]
                ),
            }
        return aux_losses, aux_outputs

    @torch.compiler.disable
    def do_unique_feature_quantization(
        self, f1, u1, inv1, f2, u2, inv2, data, shape, *, n1_valid=None, n2_valid=None
    ):
        batch_size, _, H, W = shape
        real_mask = None if self.training else data.get("is_real")
        if real_mask is None and not self.training:
            real_mask = torch.ones(batch_size, dtype=torch.bool, device=f1.device)
        f1_vq, info_1 = self._quantize_unique_line_feature(
            f1, u1, inv1, 0, real_mask, batch_size, 2, H, W, n_valid=n1_valid
        )
        f2_vq, info_2 = self._quantize_unique_line_feature(
            f2, u2, inv2, 1, real_mask, batch_size, 2, H, W, n_valid=n2_valid
        )
        aux_losses, aux_outputs = self._build_vq_aux(f1_vq, info_1, info_2)
        return f1_vq, f2_vq, aux_losses, aux_outputs

    @torch.compiler.disable
    def do_feature_quantization(self, feature, data):
        line_encoding = data["line_encoding"]  # [B, 4, H, W]

        real_mask = None if self.training else data.get("is_real")
        if real_mask is None and not self.training:
            real_mask = torch.ones(
                len(line_encoding), dtype=torch.bool, device=line_encoding.device
            )
        feature_vq_1, info_1 = self._quantize_line_feature(
            feature[:, :2], line_encoding[:, :2], 0, real_mask
        )
        feature_vq_2, info_2 = self._quantize_line_feature(
            feature[:, 2:], line_encoding[:, 2:], 1, real_mask
        )
        feature_vq = torch.cat([feature_vq_1, feature_vq_2], dim=1)  # [B, 4, dim_feature, H, W]
        aux_losses, aux_outputs = self._build_vq_aux(feature, info_1, info_2)
        return feature_vq, aux_losses, aux_outputs



@MODELS.register("mix9svq")
class Mix9sVQNet(LineFeatureVQMixin, Mix9sNet):
    # VQ search dominates this graph; forcing the inherited GEMM lowering was
    # slower in repeated complete-step measurements.
    inductor_config = {}

    def __init__(
        self,
        dim_middle=128,
        dim_feature=64,
        dim_policy=32,
        dim_value=64,
        dim_dwconv=32,
        input_type="basicns",
        codebook_size=16384,
        num_codebooks=1,
        **vq_kwargs,
    ):
        super().__init__(
            dim_middle=dim_middle,
            dim_feature=dim_feature,
            dim_policy=dim_policy,
            dim_value=dim_value,
            dim_dwconv=dim_dwconv,
            input_type=input_type,
        )
        self._init_line_feature_vq(dim_feature, codebook_size, num_codebooks, **vq_kwargs)

    @property
    def name(self):
        _, f, p, v, d = self.model_size
        return f"mix9svq_{self.input_type}_{f}f{p}p{v}v{d}d{self.codebook_size}c"



@MODELS.register("mix10vq")
class Mix10VQNet(LineFeatureVQMixin, Mix10Net):
    """Mix10 with independent line-feature codebooks for its two mappings."""

    inductor_config = {}

    def __init__(
        self,
        dim_middle=192,
        dim_feature=96,
        dim_dwconv=32,
        dim_value=64,
        input_type="basicns",
        codebook_size=16384,
        num_codebooks=1,
        mapping_norm="none",
        feature_norm="none",
        spherical_feature=False,
        freeze_mapping=False,
        feature_range_loss=False,
        **vq_kwargs,
    ):
        if input_type not in ("basicns", "basic-nostm"):
            raise ValueError("Mix10VQ requires a two-plane basic input without side to move")
        if mapping_norm != "none" or feature_norm != "none" or spherical_feature:
            raise ValueError("Mix10VQ requires unnormalized, non-spherical line features")
        if type(codebook_size) is not int or not 1 <= codebook_size <= 65536:
            raise ValueError("codebook_size must be an integer in [1, 65536]")
        if type(num_codebooks) is not int or num_codebooks < 1 or dim_feature % num_codebooks:
            raise ValueError("num_codebooks must be a positive integer dividing dim_feature")
        super().__init__(
            dim_middle=dim_middle,
            dim_feature=dim_feature,
            dim_dwconv=dim_dwconv,
            dim_value=dim_value,
            input_type=input_type,
            mapping_norm=mapping_norm,
            feature_norm=feature_norm,
            spherical_feature=spherical_feature,
        )
        self.feature_range_loss = feature_range_loss
        if freeze_mapping:
            self.mapping1.requires_grad_(False)
            self.mapping2.requires_grad_(False)
        self._init_line_feature_vq(dim_feature, codebook_size, num_codebooks, **vq_kwargs)

        for layer in self.vq_layers:
            for vq in layer.vq_modules:
                vq._exact_forward = True

    def _feature_aux_losses(self, feature):
        if not self.feature_range_loss:
            return {}
        penalty = F.relu(feature.float().abs() - 511 / 32)
        loss = (
            penalty.mean()
            if self.training
            else ("feature_range_loss", penalty.flatten(1).mean(dim=1))
        )
        return {"feature_range": loss}

    def _empty_vq_outputs(self, feature):
        # Keep the trainer's metric schema fixed while codebooks collect inputs.
        if not self.training:
            raise ValueError("Mix10VQ evaluation requires initialized codebooks")
        zero = feature.new_zeros((), dtype=torch.float32)
        losses = {"vq": zero}
        outputs = {
            name: zero
            for name in (
                "vq_perplexity", "vq_normed_perplexity", "vq_cluster_size_q01",
                "vq_cluster_size_q10", "vq_cluster_size_q50", "vq_cluster_size_q90",
                "vq_cluster_size_q99", "vq_num_expired_codes",
            )
        }
        return losses, outputs

    @property
    def name(self):
        _, f, d, v = self.model_size
        return f"mix10vq_{self.input_type}_{f}f{d}d{v}v{self.codebook_size}c{self.num_codebooks}g"



@MODELS.register("mix10vq_dictionary")
class Mix10VQDictionaryNet(Mix10Net):
    """Reuse Mix10 heads while learning the vectors behind a fixed line table.

    Features come directly from the dictionary; no Mapping modules are created.
    """

    def __init__(
        self,
        dim_middle=192,
        dim_feature=96,
        dim_dwconv=32,
        dim_value=64,
        input_type="basicns",
        codebook_size=16384,
        mapping_norm="none",
        feature_norm="none",
        spherical_feature=False,
        block_reconstruction=False,
    ):
        if input_type not in ("basicns", "basic-nostm"):
            raise ValueError("Dictionary features require a two-plane input without side to move")
        if dim_feature != 96 or type(codebook_size) is not int or codebook_size not in (16384, 65536):
            raise ValueError("The dictionary candidate requires 16384 or 65536 codes with 96 channels")
        if mapping_norm != "none" or feature_norm != "none" or spherical_feature:
            raise ValueError("Dictionary features require unnormalized, non-spherical features")
        super().__init__(
            dim_middle=dim_middle,
            dim_feature=dim_feature,
            dim_dwconv=dim_dwconv,
            dim_value=dim_value,
            input_type=input_type,
            mapping_norm=mapping_norm,
            feature_norm=feature_norm,
            spherical_feature=spherical_feature,
        )
        self.codebook_size = codebook_size
        self.num_codebooks = 1
        self.block_reconstruction = bool(block_reconstruction)
        self.block_reconstruction_active = True
        self.centroids = nn.Parameter(torch.zeros(2, codebook_size, dim_feature))
        self.register_buffer(
            "assignments", torch.full((2, NUM_LINE_ENCODINGS), -1, dtype=torch.int32)
        )
        self.register_buffer("dictionary_initialized", torch.tensor(False))
        self.register_buffer("dictionary_intervention_step", torch.zeros((), dtype=torch.int64))
        self.register_buffer("dictionary_intervention_count", torch.zeros((), dtype=torch.int64))
        self._dictionary_initialized_python = False

    def _init_mapping(self, dim_input, dim_middle, dim_feature, mapping_norm):
        """Dictionary lookup replaces both Mapping networks."""

    def _load_from_state_dict(self, *args, **kwargs):
        super()._load_from_state_dict(*args, **kwargs)
        self._dictionary_initialized_python = None

    def is_dictionary_initialized(self):
        if self._dictionary_initialized_python is None:
            self._dictionary_initialized_python = bool(self.dictionary_initialized.item())
        return self._dictionary_initialized_python

    def _validate_dictionary_tensors(self, codes, assignments):
        """Check dictionary contents shared by installation and export."""
        if tuple(codes.shape) != (2, self.codebook_size, self.model_size[1]) or not codes.is_floating_point():
            raise ValueError("Dictionary codes must be floating point with shape [2,codebook_size,96]")
        if tuple(assignments.shape) != (2, NUM_LINE_ENCODINGS) or assignments.dtype not in (
            torch.uint8, torch.uint16, torch.int8, torch.int16, torch.int32, torch.int64,
        ):
            raise ValueError("Dictionary assignments must be integers with shape [2,442503]")
        if not bool(torch.isfinite(codes).all()):
            raise ValueError("Dictionary codes must be finite")
        indices = assignments.to(torch.int64)
        if int(indices.min()) < 0 or int(indices.max()) >= self.codebook_size:
            raise ValueError("Dictionary assignments are outside the codebook")
        return indices

    @torch.no_grad()
    def set_dictionary(self, codes, assignments):
        """Install source code vectors and complete per-family line assignments."""
        codes = torch.as_tensor(codes, device=self.centroids.device)
        assignments = torch.as_tensor(assignments, device=self.assignments.device)
        indices = self._validate_dictionary_tensors(codes, assignments)
        self.centroids.copy_(codes.to(self.centroids.dtype))
        self.assignments.copy_(indices.to(self.assignments.dtype))
        self.dictionary_initialized.fill_(True)
        self._dictionary_initialized_python = True

    def validate_dictionary(self):
        """Check the full persistent dictionary before exporting a payload."""
        if not bool(self.dictionary_initialized.item()):
            raise ValueError("Dictionary is not initialized")
        if self.assignments.dtype != torch.int32 or self.dictionary_initialized.dtype != torch.bool:
            raise ValueError("Dictionary persistent buffer dtypes differ from the architecture")
        for counter in (self.dictionary_intervention_step, self.dictionary_intervention_count):
            if counter.dtype != torch.int64 or counter.shape != () or int(counter) < 0:
                raise ValueError("Dictionary intervention counters must be nonnegative int64 scalars")
        self._validate_dictionary_tensors(self.centroids, self.assignments)

    def quantized_centroids(self):
        """Hard scale-32 code vectors, with a task gradient to live centroids."""
        return fake_quant(self.centroids.clamp(-16, 511 / 32), scale=32, num_bits=16)

    def dictionary_feature(self, line_encoding):
        """Return [B,4,96,H,W], retaining every occurrence's code gradient."""
        if not self.is_dictionary_initialized():
            raise ValueError("Dictionary is not initialized")
        if line_encoding.ndim != 4 or line_encoding.shape[1] != 4:
            raise ValueError("Dictionary line encoding must have shape [B,4,H,W]")
        if line_encoding.dtype not in (torch.int32, torch.int64):
            raise ValueError("Dictionary line encoding must use int32 or int64")
        batch, _, height, width = line_encoding.shape
        books = self.quantized_centroids()
        features = []
        for family in range(2):
            lines = line_encoding[:, 2 * family:2 * family + 2]
            # index_select and embedding both reject invalid or negative IDs.
            ids = self.assignments[family].index_select(0, lines.reshape(-1).long()).long()
            values = F.embedding(ids, books[family])
            features.append(values.reshape(batch, 2, height, width, self.model_size[1]))
        return torch.cat(features, dim=1).permute(0, 1, 4, 2, 3)

    def get_feature(self, data, inv_side=False):
        if inv_side:
            raise ValueError("Dictionary features require encodings for the supplied board orientation")
        input_plane = self.input_plane(data, False)
        input_plane = input_plane if isinstance(input_plane, tuple) else (input_plane,)
        feature = self.dictionary_feature(data["line_encoding"])
        if (feature.shape[0], *feature.shape[-2:]) != (
            input_plane[0].shape[0], *input_plane[0].shape[-2:]
        ):
            raise ValueError("Dictionary line encoding and input board shapes differ")
        self._trace("feature.directional", feature)
        feature = self._finish_feature(feature, input_plane)
        aux_losses = {}
        if self.block_reconstruction and self.training:
            aux_losses["block"] = self._block_reconstruction_loss(feature, data)
        return feature, aux_losses, {}, *input_plane[1:]

    def _block_reconstruction_loss(self, feature, data):
        if not self.block_reconstruction_active:
            # Preserve the training metric schema after reconstruction fades.
            return feature.new_zeros((), dtype=torch.float32)
        target = data.get("block_target")
        if not torch.is_tensor(target) or target.shape != feature.shape:
            raise ValueError("Block reconstruction requires a matching block_target tensor")
        block = (feature - target.detach()).float().square().mean()
        weight = data.get("block_weight")
        if weight is not None:
            if not torch.is_tensor(weight) or weight.shape != ():
                raise ValueError("Block weight must be a scalar device tensor")
            block = block * weight
        return block

    @property
    def weight_clipping(self):
        return [*super().weight_clipping, {
            "params": ["centroids"], "min_weight": -16, "max_weight": 511 / 32,
        }]

    @property
    def name(self):
        _, feature, dwconv, value = self.model_size
        return f"mix10vq_dictionary_{self.input_type}_{feature}f{dwconv}d{value}v{self.codebook_size}c1g"
