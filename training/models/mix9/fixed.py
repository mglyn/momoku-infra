"""Mix9s head fine-tuning on the exact line lookup and DWConv from an export."""
from pathlib import Path

import torch

from model import MODELS
from model.mixnet import Mix9sNet
from utils.quant_utils import fake_quant
from training.models.mix9.headcodec import Export


@MODELS.register("mix9_fixed")
class FixedMix9(Mix9sNet):
    def __init__(self, source, sha256, heads="both"):
        super().__init__(input_type="basicns", dim_middle=128, dim_feature=64,
                         dim_policy=32, dim_value=64, dim_dwconv=32)
        if heads not in ("both", "value", "policy"):
            raise ValueError(heads)
        del self.mapping1, self.mapping2
        exported = Export(source)
        if exported.sha != sha256:
            raise ValueError("Mix9 source hash mismatch")
        self.heads = heads
        self.source_sha = sha256
        self.load_state_dict({k: torch.from_numpy(v.copy()) for k, v in exported.params.items()})
        books, ids = exported.tables()
        # Immutable data are reloaded from the hashed source, outside EMA/optimizer state.
        self.register_buffer("books", torch.from_numpy(books), persistent=False)
        self.register_buffer("indices", torch.from_numpy(ids.astype("int32")), persistent=False)
        for name, param in self.named_parameters():
            trainable = not name.startswith("feature_dwconv.") and (
                heads == "both" or name.startswith(heads+"_"))
            param.requires_grad_(trainable)

    @property
    def name(self):
        return f"mix9_fixed_{self.heads}_{self.source_sha[:12]}"

    @torch.no_grad()
    def get_feature(self, data, inv_side=False):
        if inv_side:
            raise ValueError("Expected STM-relative line encodings")
        code = data["line_encoding"]
        if code.shape[1:] != (4, 15, 15):
            raise ValueError("Expected four 15x15 line planes")
        # Signed int16 suffices for four 10-bit values. Match the integer
        # accumulator before converting to float, even under BF16 autocast.
        acc = self.books[0][self.indices[0][code[:, 0]]]
        for d in (1, 2, 3):
            acc = acc + self.books[d//2][self.indices[d//2][code[:, d]]]
        feature = acc.clamp_min(0).permute(0, 3, 1, 2).float() / 128
        with torch.autocast(device_type=feature.device.type, enabled=False):
            dw = self.feature_dwconv(feature[:, :32]*4)
            dw = fake_quant(dw, scale=128, num_bits=16)
        return torch.cat([dw, feature[:, 32:]], dim=1), {}, {}

    @torch.no_grad()
    def export(self, source, dest):
        base = Export(Path(source))
        if self.source_sha != base.sha:
            raise ValueError("Mix9 source hash mismatch")
        base.save({k: v.detach().cpu().numpy() for k, v in self.named_parameters()}, dest)
