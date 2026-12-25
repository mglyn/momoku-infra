"""Compressed line-index and codebook serializers for MixNet VQ models."""

import io
from zlib import crc32

import numpy as np
import torch

from . import BaseSerializer, SERIALIZERS
from .mixnet import Mix9NetSerializer, Mix10NetSerializer, generate_base3_permutation
from ..mixnet_vq import (
    Mix9sVQNet,
    Mix9sVQDictionaryNet,
    Mix10VQNet,
    Mix10VQDictionaryNet,
)
from utils.misc_utils import ascii_hist


@SERIALIZERS.register("mix9svq")
class Mix9svqNetSerializer(Mix9NetSerializer):
    """
    Mix9svqNet binary serializer.

    The VQ mapping prefix differs from Mix9, while the quantized head layout
    is identical to the default Mix9 layout and reuses its exporters.

    The corresponding C++ language struct layout:

    template <int OutSize, int InSize>
    struct FCWeight
    {
        int8_t  weight[OutSize * InSize];
        int32_t bias[OutSize];
    };

    template <int OutSize, int InSize>
    struct StarBlockWeight
    {
        FCWeight<OutSize * 2, InSize> value_corner_up1;
        FCWeight<OutSize * 2, InSize> value_corner_up2;
        FCWeight<OutSize, OutSize>    value_corner_down;
    };

    struct alignas(simd::NativeAlignment) Weight
    {
        // 1  mapping layer
        int16_t codebook[2][65536][FeatureDim];
        uint16_t mapping_index[2][ShapeNum];

        // 2  Depthwise conv
        int16_t feature_dwconv_weight[9][FeatDWConvDim];
        int16_t feature_dwconv_bias[FeatDWConvDim];

        struct HeadBucket
        {
            // 3  Policy dynamic pointwise conv
            FCWeight<PolicyDim * 2, FeatureDim> policy_pwconv_layer_l1;
            FCWeight<PolicyPWConvDim * PolicyDim + PolicyPWConvDim, PolicyDim * 2>
                policy_pwconv_layer_l2;

            // 4  Value Group MLP (layer 1,2)
            StarBlockWeight<ValueDim, FeatureDim> value_corner;
            StarBlockWeight<ValueDim, FeatureDim> value_edge;
            StarBlockWeight<ValueDim, FeatureDim> value_center;
            StarBlockWeight<ValueDim, ValueDim>   value_quad;

            // 5  Value MLP (layer 1,2,3)
            FCWeight<ValueDim, FeatureDim + ValueDim * 4> value_l1;
            FCWeight<ValueDim, ValueDim>                  value_l2;
            FCWeight<4, ValueDim>                         value_l3;

            // 6  Policy output linear
            float policy_output_weight[16];
            float policy_output_bias;
            char  __padding_to_64bytes_1[44];
        } buckets[NumHeadBucket];
    };
    """

    def __init__(self, rules, boardsizes, **kwargs):
        # Keep the existing binary-only constructor instead of Mix9's optional
        # text-output mode; inheritance is used only for the shared head logic.
        BaseSerializer.__init__(self, rules, boardsizes, **kwargs)
        self.line_length = 11
        self.map_table_export_batch_size = 4096

    @property
    def is_binary(self) -> bool:
        return True

    def arch_hash(self, model: Mix9sVQNet) -> int:
        assert model.input_plane.dim_plane == 2
        _, dim_feature, dim_policy, dim_value, dim_dwconv = model.model_size
        hash = crc32(b"Mix9sVQNet")
        hash ^= crc32(model.input_type.encode("utf-8"))
        print(f"Mix9sVQ ArchHashBase: {hex(hash)}")

        assert dim_feature % 8 == 0, f"dim_feature must be a multiply of 8"
        assert dim_policy % 8 == 0, f"dim_policy must be a multiply of 8"
        assert dim_value % 8 == 0, f"dim_value must be a multiply of 8"
        assert dim_dwconv % 8 == 0, f"dim_dwconv must be a multiply of 8"
        hash ^= (
            (dim_feature // 8)
            | ((dim_policy // 8) << 8)
            | ((dim_value // 8) << 14)
            | ((dim_dwconv // 8) << 20)
        )
        return hash

    def _export_map_table(self, model: Mix9sVQNet, device, line, mapping_idx):
        """
        Export line -> feature mapping table.
        Args:
            line: shape (N, Length)
        Returns:
            features: shape (N, Length, dim_feature)
        """
        N, L = line.shape
        us, opponent = line == 1, line == 2
        line = np.stack((us, opponent), axis=0)[np.newaxis]  # (1, C=2, N, L)
        line = torch.tensor(line, dtype=torch.float32, device=device)

        batch_size = self.map_table_export_batch_size
        batch_num = 1 + (N - 1) // batch_size
        map_table = []
        for i in range(batch_num):
            start = i * batch_size
            end = min((i + 1) * batch_size, N)

            mapping = getattr(model, f"mapping{mapping_idx}")
            feature = mapping(line[:, :, start:end], dirs=[0])[0, 0]  # (dim_feature, batch, L)
            feature = torch.clamp(feature, min=-511 / 32, max=511 / 32)
            feature = torch.permute(feature, (1, 2, 0))  # (batch, L, dim_feature)
            feature = feature.cpu().numpy()
            map_table.append(feature)

        map_table = np.concatenate(map_table, axis=0)  # (N, L, dim_feature)
        return map_table

    def _export_feature_codebook(self, model: Mix9sVQNet, device, mapping_idx):
        # export feature codebook from vq layer
        vq_layer = model.vq_layers[mapping_idx - 1]
        feature_codebook = vq_layer.codebook.cpu().numpy()  # (num_codebooks, codebook_size, dim_feature)
        assert feature_codebook.shape[:2] == (model.num_codebooks, model.codebook_size)
        ascii_hist(f"mapping {mapping_idx} codebook", feature_codebook)
        feature_codebook_clipped = np.clip(feature_codebook, a_min=-16, a_max=511 / 32)
        num_params_clipped = np.sum(feature_codebook != feature_codebook_clipped)
        feature_codebook_quant = np.around(feature_codebook_clipped * 32).astype(np.int16)  # [-512, 511]
        print(
            f"feature codebook: clipped {num_params_clipped}/{feature_codebook.size}"
            + f", quant_range = {(feature_codebook_quant.min(), feature_codebook_quant.max())}"
        )

        # use line encoding to generate feature map
        from dataset.pipeline.line_encoding import (
            get_total_num_encoding,
            get_encoding_usage_flags,
            transform_lines_to_line_encoding,
        )

        # generate line features
        num_encoding = get_total_num_encoding(self.line_length)
        usage_flags = get_encoding_usage_flags(self.line_length)  # (N,) bool
        feature_map = np.zeros((num_encoding, model.model_size[1]), dtype=np.float32)
        for l in reversed(range(1, self.line_length + 1)):
            lines = generate_base3_permutation(l)
            idxs = transform_lines_to_line_encoding(lines, self.line_length)  # (n, 11)
            map_table = self._export_map_table(model, device, lines, mapping_idx)
            rows = np.arange(idxs.shape[0])[:, None]  # (n, 1)
            feature_map[idxs, :] = map_table[rows, np.arange(l), :]

        feature_map = torch.from_numpy(feature_map).to(device)  # (N, dim_feature)
        _, info, _ = vq_layer(feature_map)
        feature_index = info["embed_indices"]  # (N, num_codebooks)
        feature_index = feature_index.cpu().numpy()
        # usage_flags is an int8 0/1 array: `~usage_flags` would be a bitwise
        # NOT ({-1,-2}) used as row indices, corrupting the last two (used)
        # encodings instead of masking the unused ones.
        feature_index[usage_flags == 0] = 0  # unused codebook index is set to 0
        assert model.codebook_size <= 65536, "assume uint16 for codebook index now"
        assert feature_index.min() >= 0, "feature index should be >= 0"
        assert feature_index.max() < model.codebook_size, "feature index should be < codebook_size"
        feature_index = feature_index.astype(np.uint16)

        for codebook_idx in range(model.num_codebooks):
            index_bincount = np.bincount(feature_index[:, codebook_idx], minlength=model.codebook_size)
            usecount_bincount = np.bincount(index_bincount)

            # print the distribution of feature usage count
            print(f"mapping {mapping_idx} codebook {codebook_idx} usecount distribution:")
            print(f"  0: {usecount_bincount[0]}")
            print(f"  1-9: {usecount_bincount[1:10].sum()}")
            print(f"  10-99: {usecount_bincount[10:100].sum()}")
            print(f"  100-999: {usecount_bincount[100:1000].sum()}")
            print(f"  1000-4999: {usecount_bincount[1000:5000].sum()}")
            print(f"  5000-9999: {usecount_bincount[5000:10000].sum()}")
            for i in np.nonzero(usecount_bincount[10000:])[0]:
                print(f"  {10000 + i}: {usecount_bincount[10000 + i]}")

            # reset unused codebook to zeros
            print(f"Reset {usecount_bincount[0]} unused codebook to zeros")
            feature_codebook_quant[codebook_idx, index_bincount == 0] = 0

        return feature_codebook_quant, feature_index

    def serialize(self, out: io.RawIOBase, model: Mix9sVQNet, device):
        feature_codebook1, feature_index1 = self._export_feature_codebook(model, device, 1)
        feature_codebook2, feature_index2 = self._export_feature_codebook(model, device, 2)
        feat_dwconv_weight, feat_dwconv_bias = self._export_feature_dwconv(model)
        (
            policy_pwconv_layer_l1_weight,
            policy_pwconv_layer_l1_bias,
            policy_pwconv_layer_l2_weight,
            policy_pwconv_layer_l2_bias,
            policy_output_weight,
            policy_output_bias,
        ) = self._export_policy_pwconv(model)
        corner_weights = self._export_star_block(model, "value_corner")
        edge_weights = self._export_star_block(model, "value_edge")
        center_weights = self._export_star_block(model, "value_center")
        quad_weights = self._export_star_block(model, "value_quad")
        l1_weight, l1_bias, l2_weight, l2_bias, l3_weight, l3_bias = self._export_value(model)

        # Since each quantized feature is in [-512, 511] range, they only uses 10 bits,
        # here we write compressed uint64 streams to save space.
        def write_features_compressed(feature_codebook, feature_bits=10):
            features_i16 = feature_codebook.reshape(-1).astype("<i2")  # (num_codes*FC,)
            bitmask = np.uint64(2**feature_bits - 1)
            uint64 = np.uint64(0)
            bits_used = 0
            uint64_written = 0
            for i in range(features_i16.shape[0]):
                v = features_i16[i].astype(np.uint64) & bitmask
                uint64 |= v << np.uint64(bits_used)
                if 64 - bits_used >= feature_bits:
                    bits_used += feature_bits
                else:
                    out.write(uint64.tobytes())
                    uint64_written += 1
                    uint64 = v >> np.uint64(64 - bits_used)
                    bits_used = feature_bits - (64 - bits_used)
            if bits_used > 0:
                out.write(uint64.tobytes())
                uint64_written += 1
            original_num_bytes = features_i16.size * 2
            compressed_num_bytes = uint64_written * 8
            compression_rate = 100 * (compressed_num_bytes / original_num_bytes)
            print(
                f"write feature compressed: {original_num_bytes} -> {compressed_num_bytes}"
                f" bytes ({compression_rate:.2f}%)"
            )

        # int16_t codebook[2][65536][FeatureDim];
        write_features_compressed(feature_codebook1)
        write_features_compressed(feature_codebook2)

        # Write feature index as uint16
        def write_feature_index(feature_index):
            feature_index = feature_index.reshape(-1).astype("<u2")
            out.write(feature_index.tobytes())

        # int16_t mapping_index[2][ShapeNum];
        write_feature_index(feature_index1)
        write_feature_index(feature_index2)

        # int16_t feature_dwconv_weight[9][FeatureDWConvDim];
        # int16_t feature_dwconv_bias[FeatureDWConvDim];
        out.write(feat_dwconv_weight.astype("<i2").tobytes())
        out.write(feat_dwconv_bias.astype("<i2").tobytes())

        # FCWeight<PolicyDim * 2, FeatureDim> policy_pwconv_layer_l1;
        # FCWeight<PolicyPWConvDim * PolicyDim + PolicyPWConvDim, PolicyDim * 2> policy_pwconv_layer_l2;
        out.write(policy_pwconv_layer_l1_weight.astype("<i1").tobytes())
        out.write(policy_pwconv_layer_l1_bias.astype("<i4").tobytes())
        out.write(policy_pwconv_layer_l2_weight.astype("<i1").tobytes())
        out.write(policy_pwconv_layer_l2_bias.astype("<i4").tobytes())

        # StarBlockWeight<ValueDim, FeatureDim> value_corner;
        # StarBlockWeight<ValueDim, FeatureDim> value_edge;
        # StarBlockWeight<ValueDim, FeatureDim> value_center;
        # StarBlockWeight<ValueDim, ValueDim>   value_quad;
        def write_star_block(weights):
            out.write(weights[0].astype("<i1").tobytes())
            out.write(weights[1].astype("<i4").tobytes())
            out.write(weights[2].astype("<i1").tobytes())
            out.write(weights[3].astype("<i4").tobytes())
            out.write(weights[4].astype("<i1").tobytes())
            out.write(weights[5].astype("<i4").tobytes())

        write_star_block(corner_weights)
        write_star_block(edge_weights)
        write_star_block(center_weights)
        write_star_block(quad_weights)

        # FCWeight<ValueDim, FeatureDim + ValueDim * 4> value_l1;
        # FCWeight<ValueDim, ValueDim>                  value_l2;
        # FCWeight<4, ValueDim>                         value_l3;
        out.write(l1_weight.astype("<i1").tobytes())
        out.write(l1_bias.astype("<i4").tobytes())
        out.write(l2_weight.astype("<i1").tobytes())
        out.write(l2_bias.astype("<i4").tobytes())
        # pad l3 weights to have at least output dim = 4
        l3_weight = np.concatenate([l3_weight, np.zeros_like(l3_weight[:1])], axis=0)
        l3_bias = np.concatenate([l3_bias, np.zeros_like(l3_bias[:1])], axis=0)
        out.write(l3_weight.astype("<i1").tobytes())
        out.write(l3_bias.astype("<i4").tobytes())

        # float policy_output_weight[16];
        # float policy_output_bias;
        out.write(policy_output_weight.astype("<f4").tobytes())
        out.write(policy_output_bias.astype("<f4").tobytes())
        # char  __padding_to_64bytes_1[44];
        out.write(np.zeros(44, dtype="<i1").tobytes())


@SERIALIZERS.register("mix9svq_dictionary")
class Mix9sVQDictionaryNetSerializer(Mix9svqNetSerializer):
    """Serialize a Mix9sVQDictionaryNet into the exact standard Mix9sVQ binary format."""

    @staticmethod
    def _write_codebook_fast(out: io.RawIOBase, feature_codebook: np.ndarray) -> None:
        """Vectorized signed 10-bit packing, bit-identical to Mix9svqNetSerializer."""
        values = feature_codebook.reshape(-1).astype("<i2").astype(np.int64).astype(np.uint64) & np.uint64(1023)
        if values.size % 32 != 0:
            raise ValueError(f"Expected codebook element count divisible by 32, got {values.size}")
        words = np.zeros((values.size * 10) // 64, dtype=np.uint64)
        for lane in range(32):
            lane_values = values[lane::32]
            positions = np.arange(lane_values.size, dtype=np.int64) * 5 + (lane * 10) // 64
            shift = (lane * 10) % 64
            words[positions] |= lane_values << np.uint64(shift)
            if shift > 54:
                words[positions + 1] |= lane_values >> np.uint64(64 - shift)
        out.write(words.astype("<u8").tobytes())

    def _validate_model(self, model):
        if not isinstance(model, Mix9sVQDictionaryNet):
            raise ValueError("Mix9sVQDictionaryNetSerializer requires a Mix9sVQDictionaryNet model")
        if model.training:
            raise ValueError("Mix9sVQDictionaryNet export requires evaluation mode")
        if model.num_codebooks != 1:
            raise ValueError("Mix9sVQDictionaryNet export requires one index per mapping")
        if model.input_type != "basicns":
            raise ValueError(
                f"Mix9sVQDictionaryNet export requires input_type='basicns' for Momoku compatibility, got {model.input_type!r}"
            )
        if model.codebook_size != 65536:
            raise ValueError(
                f"Mix9sVQDictionaryNet export requires codebook_size=65536 for Momoku compatibility, got {model.codebook_size}"
            )
        model.validate_dictionary()

    @torch.no_grad()
    def _export_feature_codebook(self, model: Mix9sVQDictionaryNet, device, mapping_idx):
        if mapping_idx not in (1, 2):
            raise ValueError("Dictionary mapping index must be 1 or 2")
        family = mapping_idx - 1
        codes = model.quantized_centroids()[family].detach().cpu().numpy()
        codes_i16 = np.rint(np.clip(codes, -16, 511 / 32) * 32).astype(np.int16)
        indices_u16 = model.assignments[family].detach().cpu().numpy().astype(np.uint16)
        bincount = np.bincount(indices_u16, minlength=model.codebook_size)
        codes_i16[bincount == 0] = 0
        return codes_i16[None, ...], indices_u16.reshape(-1, 1)

    def serialize(self, out: io.RawIOBase, model: Mix9sVQDictionaryNet, device):
        self._validate_model(model)
        feature_codebook1, feature_index1 = self._export_feature_codebook(model, device, 1)
        feature_codebook2, feature_index2 = self._export_feature_codebook(model, device, 2)
        feat_dwconv_weight, feat_dwconv_bias = self._export_feature_dwconv(model)
        (
            policy_pwconv_layer_l1_weight,
            policy_pwconv_layer_l1_bias,
            policy_pwconv_layer_l2_weight,
            policy_pwconv_layer_l2_bias,
            policy_output_weight,
            policy_output_bias,
        ) = self._export_policy_pwconv(model)
        corner_weights = self._export_star_block(model, "value_corner")
        edge_weights = self._export_star_block(model, "value_edge")
        center_weights = self._export_star_block(model, "value_center")
        quad_weights = self._export_star_block(model, "value_quad")
        l1_weight, l1_bias, l2_weight, l2_bias, l3_weight, l3_bias = self._export_value(model)

        self._write_codebook_fast(out, feature_codebook1)
        self._write_codebook_fast(out, feature_codebook2)
        out.write(feature_index1.reshape(-1).astype("<u2").tobytes())
        out.write(feature_index2.reshape(-1).astype("<u2").tobytes())
        out.write(feat_dwconv_weight.astype("<i2").tobytes())
        out.write(feat_dwconv_bias.astype("<i2").tobytes())

        out.write(policy_pwconv_layer_l1_weight.astype("<i1").tobytes())
        out.write(policy_pwconv_layer_l1_bias.astype("<i4").tobytes())
        out.write(policy_pwconv_layer_l2_weight.astype("<i1").tobytes())
        out.write(policy_pwconv_layer_l2_bias.astype("<i4").tobytes())

        for weights in (corner_weights, edge_weights, center_weights, quad_weights):
            out.write(weights[0].astype("<i1").tobytes())
            out.write(weights[1].astype("<i4").tobytes())
            out.write(weights[2].astype("<i1").tobytes())
            out.write(weights[3].astype("<i4").tobytes())
            out.write(weights[4].astype("<i1").tobytes())
            out.write(weights[5].astype("<i4").tobytes())

        out.write(l1_weight.astype("<i1").tobytes())
        out.write(l1_bias.astype("<i4").tobytes())
        out.write(l2_weight.astype("<i1").tobytes())
        out.write(l2_bias.astype("<i4").tobytes())
        l3_weight_pad = np.concatenate([l3_weight, np.zeros_like(l3_weight[:1])], axis=0)
        l3_bias_pad = np.concatenate([l3_bias, np.zeros_like(l3_bias[:1])], axis=0)
        out.write(l3_weight_pad.astype("<i1").tobytes())
        out.write(l3_bias_pad.astype("<i4").tobytes())

        out.write(policy_output_weight.astype("<f4").tobytes())
        out.write(policy_output_bias.astype("<f4").tobytes())
        out.write(np.zeros(44, dtype="<i1").tobytes())



@SERIALIZERS.register("mix10vq")
class Mix10VQNetSerializer(Mix10NetSerializer):
    """Packed signed 10-bit codebooks, uint16 line indices, then the Mix10 head.

    The two codebooks are ordered [mapping, group, code, channel], and the
    index tables [mapping, line_encoding, group]. Each codebook stream ends
    at a uint64 boundary. Architecture identity includes the code count and
    group count, which a consumer must match before reading this payload.
    """

    def _validate_model(self, model):
        modules = [vq for layer in model.vq_layers for vq in layer.vq_modules]
        if model.training or any(vq.training for vq in modules):
            raise ValueError("Mix10VQ export requires evaluation mode")
        if any(not bool(vq.inited.item()) for vq in modules):
            raise ValueError("Mix10VQ export requires initialized codebooks")
        _, channels, dwconv, value = model.model_size
        if any(dim % 8 for dim in (channels, dwconv, value)):
            raise ValueError("Mix10VQ export dimensions must be multiples of eight")

    def arch_hash(self, model: Mix10VQNet) -> int:
        self._validate_model(model)
        _, channels, dwconv, value = model.model_size
        layout = (
            f"Mix10VQNet:v1:{model.input_type}:{channels}:{dwconv}:{value}:"
            f"{model.codebook_size}:{model.num_codebooks}"
        )
        return crc32(layout.encode("utf-8"))

    @torch.no_grad()
    def _export_map_table(self, model, device, line, mapping_idx):
        features = super()._export_map_table(model, device, line, mapping_idx)
        return np.clip(features, -511 / 32, 511 / 32)

    @torch.no_grad()
    def _export_feature_codebook(self, model, device, mapping_idx):
        from dataset.pipeline.line_encoding import (
            get_total_num_encoding, get_encoding_usage_flags, transform_lines_to_line_encoding,
        )

        layer = model.vq_layers[mapping_idx - 1]
        codebook = layer.codebook.detach().cpu().numpy()
        quantized = np.around(np.clip(codebook, -16, 511 / 32) * 32).astype(np.int16)
        count = get_total_num_encoding(self.line_length)
        features = np.zeros((count, model.model_size[1]), dtype=np.float32)
        for length in reversed(range(1, self.line_length + 1)):
            lines = generate_base3_permutation(length)
            encodings = transform_lines_to_line_encoding(lines, self.line_length)
            table = self._export_map_table(model, device, lines, mapping_idx)
            features[encodings, :] = table[np.arange(len(lines))[:, None], np.arange(length), :]

        indices = np.zeros((count, model.num_codebooks), dtype=np.uint16)
        # Bound device memory and use the same pure search as inference.
        for begin in range(0, count, self.map_table_export_batch_size):
            end = min(begin + self.map_table_export_batch_size, count)
            batch = torch.from_numpy(features[begin:end]).to(device)
            groups = batch.chunk(model.num_codebooks, dim=-1)
            for group, (vq, values) in enumerate(zip(layer.vq_modules, groups)):
                indices[begin:end, group] = vq.indices_for(values.contiguous()).cpu().numpy()
        indices[get_encoding_usage_flags(self.line_length) == 0] = 0
        return quantized, indices

    @staticmethod
    def _write_codebook(out, codebook):
        values = codebook.reshape(-1).astype(np.int64).astype(np.uint64) & np.uint64(1023)
        words = np.zeros((len(values) * 10 + 63) // 64, dtype=np.uint64)
        # Every 32 values occupy exactly five uint64 words.
        for lane in range(32):
            lane_values = values[lane::32]
            positions = np.arange(len(lane_values)) * 5 + (lane * 10) // 64
            shift = (lane * 10) % 64
            words[positions] |= lane_values << np.uint64(shift)
            if shift > 54:
                words[positions + 1] |= lane_values >> np.uint64(64 - shift)
        out.write(words.astype("<u8").tobytes())

    def _serialize_mapping(self, out, model, device):
        self._validate_model(model)
        exports = [self._export_feature_codebook(model, device, i) for i in (1, 2)]
        for codebook, _ in exports:
            self._write_codebook(out, codebook)
        for _, indices in exports:
            out.write(indices.astype("<u2").tobytes())



@SERIALIZERS.register("mix10vq_dictionary")
class Mix10VQDictionaryNetSerializer(Mix10VQNetSerializer):
    """Reuse the one-index Mix10VQ payload and the unchanged Mix10 head.

    Architecture hashing describes the lookup payload, so matching dimensions
    share its identity. This is a format statement, not an external engine test.
    """

    def _validate_model(self, model):
        if not isinstance(model, Mix10VQDictionaryNet):
            raise ValueError("Dictionary export requires a dictionary model")
        if model.training:
            raise ValueError("Dictionary export requires evaluation mode")
        if model.num_codebooks != 1:
            raise ValueError("Dictionary export requires one index per mapping")
        _, channels, dwconv, value = model.model_size
        if any(dim % 8 for dim in (channels, dwconv, value)):
            raise ValueError("Dictionary export dimensions must be multiples of eight")
        model.validate_dictionary()

    @torch.no_grad()
    def _export_feature_codebook(self, model, device, mapping_idx):
        # The export boundary validates the model before converting either family.
        if mapping_idx not in (1, 2):
            raise ValueError("Dictionary mapping index must be 1 or 2")
        family = mapping_idx - 1
        codes = model.quantized_centroids()[family].detach().cpu().numpy()
        codes = np.rint(codes * 32).astype(np.int16)[None, ...]
        indices = model.assignments[family].detach().cpu().numpy()
        return codes, indices.astype(np.uint16).reshape(-1, 1)
