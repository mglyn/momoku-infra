"""Create only the opening-policy arm from a completed residual-pair control."""
from pathlib import Path
import argparse
import yaml


def prepare(pair):
    src, dst = pair / "control", pair / "opening"
    cfg = yaml.safe_load((src / "stage2.yaml").read_text(encoding="utf8"))
    if cfg["model_type"] != "mix9svq" or cfg["loss_args"].get("score_residual_scale") != 0:
        raise ValueError("Expected the unweighted Mix9sVQ control")
    if not (src/"model.sha256").is_file():
        raise ValueError("Missing completed control")
    cfg["rundir"] = str(dst / "mix9svq")
    cfg["loss_args"]["opening_policy"] = True
    dst.mkdir(exist_ok=False)
    (dst / "stage2.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf8")
    (dst / "ema-name").write_bytes((src / "ema-name").read_bytes())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pair", required=True, type=Path)
    prepare(p.parse_args().pair.resolve())
