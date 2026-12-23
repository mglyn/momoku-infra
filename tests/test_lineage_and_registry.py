"""Unit tests for data_registry.yaml, datagen/lineage.py, build_dataset guardrails, and WB6."""
from __future__ import annotations

import gzip
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from datagen import build_dataset as bd  # noqa: E402
from datagen import lineage  # noqa: E402
from eval import model_checkup as mc  # noqa: E402


class TestDataRegistryAndLineage(unittest.TestCase):
    def test_checked_in_registry_is_valid_and_marks_old_ab_deprecated(self):
        reg = lineage.load_registry(lineage.DEFAULT_REGISTRY_PATH)
        pools = reg["pools"]
        for dep_id in ("AB-v1a-w1", "AB-v1b-w2", "AB-v2a-w3", "AB-v2b-w4", "AB-v2c-cf10", "TEACHER-dsv9-orphan"):
            self.assertIn(dep_id, pools)
            self.assertEqual(pools[dep_id]["status"], "deprecated")
            self.assertTrue(pools[dep_id]["defect_reason"].strip())
        self.assertEqual(pools["MCTS-v3-gold"]["status"], "active")
        self.assertTrue(pools["MCTS-v3-gold"]["mainline"])
        self.assertEqual(pools["MCTS-v5-tight"]["status"], "active")
        self.assertTrue(pools["MCTS-v5-tight"]["mainline"])
        self.assertEqual(pools["AB-v3-bal5"]["status"], "quarantined")

    def test_validate_sources_blocks_deprecated_and_v1_and_unregistered(self):
        reg = lineage.load_registry(lineage.DEFAULT_REGISTRY_PATH)
        # Deprecated AB pool rejected fail-closed
        with self.assertRaisesRegex(ValueError, "AB-v1a-w1.*deprecated"):
            lineage.validate_sources_against_registry(
                mcts_sources=[{"name": "gold", "pool_id": "MCTS-v3-gold"}],
                ab_sources=[{"name": "w1", "pool_id": "AB-v1a-w1"}],
                registry=reg,
                allow_deprecated=False,
                allow_quarantined=True,
                min_ab_record_version=1,
            )
        # Missing pool_id rejected
        with self.assertRaisesRegex(ValueError, "missing required 'pool_id'"):
            lineage.validate_sources_against_registry(
                mcts_sources=[{"name": "gold"}],
                ab_sources=[],
                registry=reg,
            )
        # Quarantined pool rejected when allow_quarantined=False
        with self.assertRaisesRegex(ValueError, "quarantined.*AB-v3-bal5"):
            lineage.validate_sources_against_registry(
                mcts_sources=[{"name": "gold", "pool_id": "MCTS-v3-gold"}],
                ab_sources=[{"name": "bal5", "pool_id": "AB-v3-bal5"}],
                registry=reg,
                allow_quarantined=False,
            )
        # v1 AB rejected when min_ab_record_version=2 even with allow_deprecated=True
        with self.assertRaisesRegex(ValueError, "format_version=1 < min_ab_record_version=2"):
            lineage.validate_sources_against_registry(
                mcts_sources=[],
                ab_sources=[{"name": "w1", "pool_id": "AB-v1a-w1"}],
                registry=reg,
                allow_deprecated=True,
                min_ab_record_version=2,
            )
        # Active mainline MCTS + quarantined AB passes when allow_quarantined=True
        pl = lineage.validate_sources_against_registry(
            mcts_sources=[{"name": "gold", "pool_id": "MCTS-v3-gold"}],
            ab_sources=[{"name": "bal5", "pool_id": "AB-v3-bal5"}],
            registry=reg,
            allow_quarantined=True,
            min_ab_record_version=2,
        )
        self.assertEqual(pl["mcts_pools"]["gold"]["pool_id"], "MCTS-v3-gold")
        self.assertEqual(pl["ab_pools"]["bal5"]["pool_id"], "AB-v3-bal5")

    def test_build_dataset_blocks_v1_ab_when_min_ab_record_version_is_2(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ab_dir = root / "ab_v1"
            ab_dir.mkdir()
            rec = {
                "mv": ["7,7", "7,8", "8,7", "8,8"],
                "op": 3,
                "sc": [50],
                "dp": [12],
                "pt": [0],
                "w": "B",
                "end": "five",
            }
            with gzip.open(ab_dir / "s0000.jsonl.gz", "wt", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")
            perms, inv_perms = bd._build_d4_tables()
            bd._init_ab_worker(set(), perms, inv_perms)
            with self.assertRaisesRegex(ValueError, "record_version=1 < min_ab_record_version=2"):
                bd._process_one_ab_file_worker(
                    str(ab_dir / "s0000.jsonl.gz"),
                    0,
                    1,
                    2,  # min_ab_record_version=2
                    3,
                    224,
                    "keep",
                    200.0,
                    20000,
                    "strict_empty",
                    4,
                    False,
                )

    def test_record_model_and_trace_end_to_end(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ds_dir = root / "ds_clean"
            ds_dir.mkdir()
            manifest = {
                "schema_version": 1,
                "build_id": "20261224T010000Z_deadbeef",
                "total_written": 20000000,
                "audit_pass": True,
                "config": {
                    "kd_alpha": 0.75,
                    "mcts_pol_late_temp": 0.65,
                    "ab_policy_temp": 0.65,
                    "ab_bd_policy": "strict_empty",
                    "ab_draw_cap_policy": "keep",
                    "ply_ge55_frac": 0.11,
                },
                "mcts": {"unique_boards": 9500000, "per_source_kept": {"gold": 8000000, "tight": 2000000}},
                "ab": {"unique_boards": 9800000, "per_source_kept": {"wide50k": 10000000}},
                "pool_lineage": {
                    "registry_sha256": "abc123",
                    "mcts_pools": {
                        "gold": {"pool_id": "MCTS-v3-gold", "status": "active", "nodes_or_visits": "400v", "opening_book": "gold100k"},
                        "tight": {"pool_id": "MCTS-v5-tight", "status": "active", "nodes_or_visits": "400v", "opening_book": "gold100k"},
                    },
                    "ab_pools": {
                        "wide50k": {"pool_id": "AB-v4-wide-50k", "status": "active", "nodes_or_visits": "50k", "opening_book": "gold100k"},
                    },
                },
            }
            (ds_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            (ds_dir / "audit.json").write_text(json.dumps({"pass": True, "total_rows": 20000000}), encoding="utf-8")
            model_p = root / "model.bin.lz4"
            model_p.write_bytes(b"\x04\x22\x4d\x18fakeweight")
            s1_p = root / "s1.yaml"
            s1_p.write_text("model_type: mix9s\niterations: 740000\nbatch_size: 2048\nloss_args:\n  value_policy_ratio: 2\n", encoding="utf-8")

            card = lineage.build_model_lineage(
                model_path=model_p,
                dataset_dir=ds_dir,
                model_label="clean_v1",
                s1_config_path=s1_p,
                extra_transforms={"cap_strength": 0.05},
            )
            self.assertEqual(card["model"]["label"], "clean_v1")
            self.assertEqual(card["dataset"]["ab_sources"][0]["pool_id"], "AB-v4-wide-50k")
            self.assertEqual(card["dataset"]["ab_sources"][0]["half_pct"], 100.0)
            trace_txt = lineage.format_lineage_trace(card)
            self.assertIn("MCTS-v3-gold", trace_txt)
            self.assertIn("AB-v4-wide-50k", trace_txt)
            self.assertIn("cap_strength", trace_txt)

    def test_whitebox_uci_options_includes_policy_prune_max_depth_zero(self):
        opts = dict(mc.WHITEBOX_UCI_OPTIONS)
        self.assertEqual(opts.get("PolicyLmrMax"), 0)
        self.assertEqual(opts.get("PolicyPruneMaxDepth"), 0)
        self.assertEqual(opts.get("RazorMaxDepth"), 0)
        self.assertEqual(opts.get("FutilityMaxDepth"), 0)
        self.assertEqual(len(mc.WHITEBOX_UCI_OPTIONS), 6)


if __name__ == "__main__":
    unittest.main()
