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


def _legal_9ply_black_five_game(**extra: object) -> dict[str, object]:
    """Return a legal 9-ply Black five-in-a-row AB game (op=3, 6 searched plies)."""
    base: dict[str, object] = {
        "mv": ["7,7", "7,8", "8,7", "8,8", "9,7", "9,8", "10,7", "10,8", "11,7"],
        "op": 3,
        "sc": [20, 40, 60, 120, 200, 20000],
        "dp": [12, 12, 12, 12, 12, 12],
        "pt": [0, 0, 0, 0, 0, 0],
        "w": "B",
        "end": "five",
    }
    base.update(extra)
    return base


class TestDataRegistryAndLineage(unittest.TestCase):
    def test_checked_in_registry_is_valid_and_marks_old_ab_deprecated(self):
        reg = lineage.load_registry(lineage.DEFAULT_REGISTRY_PATH)
        pools = reg["pools"]
        for dep_id in ("AB-v1a-w1", "AB-v1b-w2", "AB-v2a-w3", "AB-v2b-w4", "AB-v2c-cf10", "TEACHER-dsv9-orphan"):
            self.assertIn(dep_id, pools)
            self.assertEqual(pools[dep_id]["status"], "deprecated")
            self.assertTrue(pools[dep_id]["defect_reason"].strip())
        for act_id in ("MCTS-v3-gold", "MCTS-v5-tight", "TEACHER-mcts-gold-b24", "TEACHER-mcts-tight-b24"):
            self.assertEqual(pools[act_id]["status"], "active")
            self.assertTrue(pools[act_id]["mainline"])
        self.assertEqual(pools["AB-v3-bal5"]["status"], "quarantined")

    def test_load_registry_normalizes_dates_and_rejects_bad_types(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Unquoted YAML date must normalize to JSON-serializable ISO string
            ok_p = root / "ok_date.yaml"
            ok_p.write_text(
                "schema_version: 1\n"
                "pools:\n"
                "  P1:\n"
                "    kind: ab\n"
                "    status: active\n"
                "    mainline: true\n"
                "    created_date: 2026-12-24\n"
                "    generator: momoku\n"
                "    nodes_or_visits: 50k\n"
                "    opening_book: gold100k\n"
                "    draw_policy: cap95\n"
                "    format_version: 2\n"
                "    defect_reason: ''\n",
                encoding="utf-8",
            )
            reg = lineage.load_registry(ok_p)
            self.assertEqual(reg["pools"]["P1"]["created_date"], "2026-12-24")
            json.dumps(reg["pools"]["P1"])  # must be JSON-serializable

            # defect_reason: null must be rejected
            bad_null = root / "bad_null.yaml"
            bad_null.write_text(
                ok_p.read_text(encoding="utf-8").replace("status: active", "status: deprecated").replace("defect_reason: ''", "defect_reason: null"),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "defect_reason.*must be a string"):
                lineage.load_registry(bad_null)

            # mainline: "false" string must be rejected
            bad_bool = root / "bad_bool.yaml"
            bad_bool.write_text(
                ok_p.read_text(encoding="utf-8").replace("mainline: true", 'mainline: "false"'),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "mainline.*YAML boolean"):
                lineage.load_registry(bad_bool)

    def test_validate_sources_blocks_deprecated_teacher_and_v1_and_unregistered(self):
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
        # Deprecated teacher cache rejected fail-closed (R1-02)
        with self.assertRaisesRegex(ValueError, "TEACHER-dsv9-orphan.*deprecated"):
            lineage.validate_sources_against_registry(
                mcts_sources=[{"name": "gold", "pool_id": "MCTS-v3-gold"}],
                ab_sources=[],
                teacher_sources=[{"name": "dsv9", "pool_id": "TEACHER-dsv9-orphan"}],
                registry=reg,
                allow_deprecated=False,
            )
        # Missing pool_id on teacher source rejected when teacher_sources passed
        with self.assertRaisesRegex(ValueError, "TEACHER source 'dsv9' is missing required 'pool_id'"):
            lineage.validate_sources_against_registry(
                mcts_sources=[],
                ab_sources=[],
                teacher_sources=[{"name": "dsv9"}],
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
        # Duplicate source name rejected (R2-02)
        with self.assertRaisesRegex(ValueError, "Duplicate TEACHER source name 'b24'"):
            lineage.validate_sources_against_registry(
                mcts_sources=[],
                ab_sources=[],
                teacher_sources=[
                    {"name": "b24", "pool_id": "TEACHER-mcts-gold-b24"},
                    {"name": "b24", "pool_id": "TEACHER-mcts-tight-b24"},
                ],
                registry=reg,
            )
        # Active mainline MCTS + quarantined AB + teacher passes when allow_quarantined=True
        pl = lineage.validate_sources_against_registry(
            mcts_sources=[{"name": "gold", "pool_id": "MCTS-v3-gold"}],
            ab_sources=[{"name": "bal5", "pool_id": "AB-v3-bal5"}],
            teacher_sources=[{"name": "t_gold", "pool_id": "TEACHER-mcts-gold-b24"}],
            registry=reg,
            allow_quarantined=True,
            min_ab_record_version=2,
        )
        self.assertEqual(pl["mcts_pools"]["gold"]["pool_id"], "MCTS-v3-gold")
        self.assertEqual(pl["ab_pools"]["bal5"]["pool_id"], "AB-v3-bal5")
        self.assertEqual(pl["teacher_pools"]["t_gold"]["pool_id"], "TEACHER-mcts-gold-b24")

    def test_ab_worker_strict_v2_blocks_default_version_bypass_and_missing_or_truncated_bd(self):
        """Regression test for R1-01 & R1-06 using a legal 9-ply Black five-in-a-row fixture."""
        perms, inv_perms = bd._build_d4_tables()
        bd._init_ab_worker(set(), perms, inv_perms)

        cases = [
            # (name, record, default_ver, min_ver, expected_err_regex_or_None)
            ("missing_v_default1_min1_compat", _legal_9ply_black_five_game(), 1, 1, None),
            ("missing_v_default1_min2_reject", _legal_9ply_black_five_game(), 1, 2, "without explicit integer `v`"),
            ("missing_v_default2_min2_reject_bypass", _legal_9ply_black_five_game(), 2, 2, "without explicit integer `v`"),
            ("v2_missing_bd_min2_reject", _legal_9ply_black_five_game(v=2), 1, 2, "missing/truncated `bd`"),
            ("v2_truncated_bd_min2_reject", _legal_9ply_black_five_game(v=2, bd=["", "", ""]), 1, 2, "missing/truncated `bd`"),
            ("v1_explicit_min2_reject", _legal_9ply_black_five_game(v=1), 2, 2, "record_version=1 < min_ab_record_version=2"),
            (
                "v2_full_bd_with_question_mark_accept",
                _legal_9ply_black_five_game(v=2, bd=["", "?", "", "L", "", "E"]),
                1,
                2,
                None,
            ),
        ]
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for name, rec, def_ver, min_ver, err_re in cases:
                with self.subTest(case=name):
                    fp = root / f"{name}.jsonl.gz"
                    with gzip.open(fp, "wt", encoding="utf-8") as fh:
                        fh.write(json.dumps(rec) + "\n")
                    call = lambda: bd._process_one_ab_file_worker(
                        str(fp),
                        0,
                        def_ver,
                        min_ver,
                        3,
                        224,
                        "keep",
                        200.0,
                        20000,
                        "strict_empty",
                        4,
                        False,
                    )
                    if err_re is not None:
                        with self.assertRaisesRegex(ValueError, err_re):
                            call()
                    else:
                        res = call()
                        self.assertEqual(res["games"], 1)
                        self.assertEqual(res["raw_plies"], 6)

    def test_check_config_matches_build_dataset_yaml_policy(self):
        """Regression test for R1-03: check-config respects YAML registry_path, allow_quarantined_pools, and ab_rows=0."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg_q = root / "q.yaml"
            cfg_q.write_text(
                f"registry_path: {lineage.DEFAULT_REGISTRY_PATH.as_posix()}\n"
                "allow_quarantined_pools: false\n"
                "allow_deprecated_pools: false\n"
                "min_ab_record_version: 2\n"
                "mcts_rows: 100\n"
                "ab_rows: 0\n"
                "raw_mcts_sources:\n"
                "  - {name: loose, src_dir: /tmp/a, pool_id: MCTS-v4-loose}\n"
                "raw_ab_sources:\n"
                "  - {name: old_w1, src_dir: /tmp/b, pool_id: AB-v1a-w1}\n"
                "teacher_sources:\n"
                "  - {name: t_gold, src_dir: /tmp/t, mode: pure_b24_npz, pool_id: TEACHER-mcts-gold-b24}\n",
                encoding="utf-8",
            )
            # allow_quarantined_pools=false rejects MCTS-v4-loose
            with self.assertRaisesRegex(ValueError, "quarantined.*MCTS-v4-loose"):
                lineage.check_build_yaml_config(cfg_q)
            # With allow_quarantined override=True, ab_rows=0 ignores inactive deprecated AB source
            ok = lineage.check_build_yaml_config(cfg_q, allow_quarantined_override=True)
            self.assertEqual(ok["mcts_pools"]["loose"]["pool_id"], "MCTS-v4-loose")
            self.assertEqual(ok["ab_pools"], {})
            self.assertEqual(ok["teacher_pools"]["t_gold"]["pool_id"], "TEACHER-mcts-gold-b24")

            # Omitting allow_quarantined_pools defaults to True (matching build_dataset.py),
            # and omitting ab_rows derives ab_rows = total_rows - mcts_rows = 0 (R2-01)
            cfg_def = root / "def.yaml"
            cfg_def.write_text(
                f"registry_path: {lineage.DEFAULT_REGISTRY_PATH.as_posix()}\n"
                "total_rows: 100\n"
                "mcts_rows: 100\n"
                "raw_mcts_sources:\n"
                "  - {name: loose, src_dir: /tmp/a, pool_id: MCTS-v4-loose}\n"
                "raw_ab_sources:\n"
                "  - {name: old_w1, src_dir: /tmp/b, pool_id: AB-v1a-w1}\n"
                "teacher_sources:\n"
                "  - {name: t_gold, src_dir: /tmp/t, mode: pure_b24_npz, pool_id: TEACHER-mcts-gold-b24}\n",
                encoding="utf-8",
            )
            ok_def = lineage.check_build_yaml_config(cfg_def)
            self.assertEqual(ok_def["mcts_pools"]["loose"]["pool_id"], "MCTS-v4-loose")
            self.assertEqual(ok_def["ab_pools"], {})

    def test_record_model_cross_checks_audit_and_separates_training_vs_tool_git_rev(self):
        """Regression test for R1-04 & R1-07."""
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
                    "teacher_pools": {
                        "t_gold": {"pool_id": "TEACHER-mcts-gold-b24", "status": "active", "nodes_or_visits": "0v 8-sym b24", "generator": "b24"},
                    },
                },
            }
            (ds_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            model_p = root / "model.bin.lz4"
            model_p.write_bytes(b"\x04\x22\x4d\x18fakeweight")
            s1_p = root / "s1.yaml"
            s1_p.write_text("model_type: mix9s\niterations: 740000\nbatch_size: 2048\nloss_args:\n  value_policy_ratio: 2\n", encoding="utf-8")
            (root / "recipe.json").write_text(json.dumps({"git_rev": "ab0d6ba", "code_sha256": "f00dbabe"}), encoding="utf-8")

            # Mismatched build_id between manifest and audit must fail closed (R1-04)
            (ds_dir / "audit.json").write_text(
                json.dumps({"build_id": "20261224T020000Z_other", "pass": True, "total_rows": 20000000}),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "build_id.*does not match"):
                lineage.build_model_lineage(model_path=model_p, dataset_dir=ds_dir, model_label="clean_v1")

            # Mismatched total_rows must fail closed (R1-04)
            (ds_dir / "audit.json").write_text(
                json.dumps({"build_id": "20261224T010000Z_deadbeef", "pass": True, "total_rows": 15000000}),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "total_written.*does not match"):
                lineage.build_model_lineage(model_path=model_p, dataset_dir=ds_dir, model_label="clean_v1")

            # Matching build_id & rows passes and picks up recipe.json provenance (R1-07)
            (ds_dir / "audit.json").write_text(
                json.dumps({"build_id": "20261224T010000Z_deadbeef", "pass": True, "total_rows": 20000000}),
                encoding="utf-8",
            )
            card = lineage.build_model_lineage(
                model_path=model_p,
                dataset_dir=ds_dir,
                model_label="clean_v1",
                s1_config_path=s1_p,
                extra_transforms={"cap_strength": 0.05},
            )
            self.assertEqual(card["model"]["label"], "clean_v1")
            self.assertTrue(card["dataset"]["audit_verified"])
            self.assertTrue(card["dataset"]["audit_pass"])
            self.assertEqual(card["training_git_rev"], "ab0d6ba")
            self.assertEqual(card["training_code_sha256"], "f00dbabe")
            self.assertEqual(card["dataset"]["ab_sources"][0]["pool_id"], "AB-v4-wide-50k")
            self.assertEqual(card["dataset"]["ab_sources"][0]["half_pct"], 100.0)
            self.assertEqual(card["dataset"]["teacher_sources"][0]["pool_id"], "TEACHER-mcts-gold-b24")
            trace_txt = lineage.format_lineage_trace(card)
            self.assertIn("MCTS-v3-gold", trace_txt)
            self.assertIn("AB-v4-wide-50k", trace_txt)
            self.assertIn("TEACHER-mcts-gold-b24", trace_txt)
            self.assertIn("f00dbabe", trace_txt)
            self.assertIn("cap_strength", trace_txt)

    def test_whitebox_uci_options_includes_policy_prune_max_depth_zero(self):
        opts = dict(mc.WHITEBOX_UCI_OPTIONS)
        self.assertEqual(opts.get("PolicyLmrMax"), 0)
        self.assertEqual(opts.get("PolicyPruneMaxDepth"), 0)
        self.assertEqual(opts.get("RazorMaxDepth"), 0)
        self.assertEqual(opts.get("FutilityMaxDepth"), 0)
        self.assertEqual(len(mc.WHITEBOX_UCI_OPTIONS), 6)

    def test_measured_stats_validation_and_draw_reporting(self):
        reg = lineage.load_registry(lineage.DEFAULT_REGISTRY_PATH)
        for pid in ("MCTS-v3-gold", "MCTS-v5-tight", "AB-v4-wide-50k"):
            ms = reg["pools"][pid].get("measured_stats")
            self.assertIsInstance(ms, dict, f"{pid} must carry measured_stats")
        self.assertAlmostEqual(reg["pools"]["MCTS-v3-gold"]["measured_stats"]["legal_mean_d"], 0.4951, places=4)
        self.assertAlmostEqual(reg["pools"]["MCTS-v5-tight"]["measured_stats"]["legal_mean_d"], 0.4161, places=4)
        self.assertAlmostEqual(reg["pools"]["AB-v4-wide-50k"]["measured_stats"]["row_draw_game_frac"], 0.3213, places=4)
        self.assertIn("D=49.5%", lineage._format_pool_draw_summary(reg["pools"]["MCTS-v3-gold"]))
        self.assertIn("rD=32.1%", lineage._format_pool_draw_summary(reg["pools"]["AB-v4-wide-50k"]))

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base_yaml = (
                "schema_version: 1\n"
                "pools:\n"
                "  P1:\n"
                "    kind: mcts\n"
                "    status: active\n"
                "    mainline: true\n"
                "    created_date: '2026-12-24'\n"
                "    generator: katago\n"
                "    nodes_or_visits: 400v\n"
                "    opening_book: gold100k\n"
                "    draw_policy: cap110\n"
                "    format_version: 1\n"
                "    defect_reason: ''\n"
            )
            # Out-of-range legal_mean_d > 1.0 must fail closed
            bad_range = root / "bad_range.yaml"
            bad_range.write_text(base_yaml + "    measured_stats:\n      legal_mean_d: 1.5\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "measured_stats.legal_mean_d"):
                lineage.load_registry(bad_range)

            # Unknown measured_stats key must fail closed
            bad_key = root / "bad_key.yaml"
            bad_key.write_text(base_yaml + "    measured_stats:\n      bogus_metric: 0.2\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unknown key"):
                lineage.load_registry(bad_key)

            # Boolean in numeric field must fail closed
            bad_bool = root / "bad_bool.yaml"
            bad_bool.write_text(base_yaml + "    measured_stats:\n      legal_mean_d: true\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "measured_stats.legal_mean_d"):
                lineage.load_registry(bad_bool)

            # Duplicate whitespace-normalized band key must fail closed (R1-05)
            bad_dup_band = root / "bad_dup_band.yaml"
            bad_dup_band.write_text(
                base_yaml + "    measured_stats:\n      ply_bands_mean_d:\n        '16-35': 0.30\n        '16-35 ': 0.50\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "duplicate normalized band key"):
                lineage.load_registry(bad_dup_band)

            # Half-level WLD breakdown propagates into model_lineage.json and format_lineage_trace
            ds_dir = root / "ds_half"
            ds_dir.mkdir()
            (ds_dir / "manifest.json").write_text(
                json.dumps(
                    {
                        "build_id": "20261224T090000Z_abc12345",
                        "total_written": 1000,
                        "mean_wld": [0.35, 0.31, 0.34],
                        "mcts": {
                            "unique_boards": 450,
                            "per_source_kept": {"gold": 500},
                            "raw_mean_wld": [0.25, 0.25, 0.50],
                            "blended_mean_wld": [0.30, 0.28, 0.42],
                        },
                        "ab": {
                            "unique_boards": 480,
                            "per_source_kept": {"ab4": 500},
                            "raw_mean_wld": [0.45, 0.35, 0.20],
                            "blended_mean_wld": [0.40, 0.34, 0.26],
                        },
                        "config": {"kd_alpha": 0.75},
                        "pool_lineage": lineage.validate_sources_against_registry(
                            mcts_sources=[{"name": "gold", "pool_id": "MCTS-v3-gold"}],
                            ab_sources=[{"name": "ab4", "pool_id": "AB-v4-wide-50k"}],
                            registry=reg,
                        ),
                    }
                ),
                encoding="utf-8",
            )
            (ds_dir / "audit.json").write_text(
                json.dumps({"build_id": "20261224T090000Z_abc12345", "pass": True, "total_rows": 1000}),
                encoding="utf-8",
            )
            model_p = root / "m.bin.lz4"
            model_p.write_bytes(b"fake")
            card = lineage.build_model_lineage(model_path=model_p, dataset_dir=ds_dir, model_label="half_test")
            self.assertEqual(card["dataset"]["mcts_raw_mean_wld"], [0.25, 0.25, 0.5])
            self.assertEqual(card["dataset"]["mcts_blended_mean_wld"], [0.3, 0.28, 0.42])
            self.assertEqual(card["dataset"]["ab_blended_mean_wld"], [0.4, 0.34, 0.26])
            self.assertEqual(card["dataset"]["mcts_sources"][0]["measured_stats"]["legal_mean_d"], 0.4951)
            trace = lineage.format_lineage_trace(card)
            self.assertIn("half_wld:", trace)
            self.assertIn("mcts_blend=[0.3, 0.28, 0.42]", trace)


if __name__ == "__main__":
    unittest.main()
