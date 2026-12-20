"""Unit tests for MCTS selfplay and Alpha-Beta datagen verified defaults."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "datagen") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "datagen"))

import momoku_ab_datagen as ab_mod  # noqa: E402


def _parse_katago_cfg(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        clean = line.split("#", 1)[0].strip()
        if not clean or "=" not in clean:
            continue
        k, v = [p.strip() for p in clean.split("=", 1)]
        out[k] = v
    return out


class TestDatagenStageDefaults(unittest.TestCase):
    def test_mcts_gold_config_has_verified_tight_draw_defaults(self):
        """Verify empirically calibrated tight-draw Freestyle 15x15 gold defaults (mix9_freestyle_gold.yaml)."""
        cfg = _parse_katago_cfg(REPO_ROOT / "katagomo/configs/selfplay_f15_5090dv2_gold.cfg")
        expected = {
            "basicRules": "FREESTYLE",
            "VCNRules": "NOVC",
            "firstPassWinRules": "false",
            "bSizes": "15",
            "allowRectangleProb": "0.0",
            "maxMovesPerGame": "110",
            "maxVisits": "400",
            "cheapSearchProb": "0.75",
            "cheapSearchVisits": "100",
            "cheapSearchTargetWeight": "0.0",
            "startPosesProb": "0.50",
            "startPosesLoadProb": "1.0",
            "sidePositionProb": "0.05",
            "allowResignation": "false",
            "allowEarlyDraw": "true",
            "earlyDrawThreshold": "0.85",
            "earlyDrawConsecTurns": "4",
            "earlyDrawProbSelfplay": "0.92",
        }
        for k, v in expected.items():
            self.assertEqual(cfg.get(k), v, f"Unexpected gold config value for {k}")

    def test_ab_datagen_cli_defaults_and_single_variable_override(self):
        parser = ab_mod.build_arg_parser()
        args = parser.parse_args([
            "--engine", "/bin/momoku",
            "--openings-dir", "/tmp/openings",
            "--official-weight", "/tmp/model.bin.lz4",
            "--output-dir", "/tmp/ab_out",
        ])
        self.assertEqual(args.nodes, 50000)
        self.assertEqual(args.hash_mb, 32)
        self.assertAlmostEqual(args.perturb_prob, 0.10)
        self.assertEqual(args.perturb_max_ply, 28)
        self.assertEqual(args.perturb_topk, 4)
        self.assertAlmostEqual(args.perturb_max_top1, 0.80)
        self.assertEqual(args.draw_min_ply, 100)
        self.assertEqual(args.draw_consec, 8)
        self.assertEqual(args.draw_max_cp, 20)
        self.assertEqual(args.draw_max_ply, 150)
        self.assertEqual(args.draw_grace_max_ply, 185)
        self.assertEqual(args.shard_games, 100)
        self.assertGreaterEqual(args.workers, 1)
        self.assertLessEqual(args.workers, 16)

        # Single-variable CLI ablation works directly without boilerplate
        abl = parser.parse_args([
            "--engine", "/bin/momoku",
            "--openings-dir", "/tmp/openings",
            "--official-weight", "/tmp/model.bin.lz4",
            "--output-dir", "/tmp/ab_out",
            "--nodes", "100000",
        ])
        self.assertEqual(abl.nodes, 100000)
        self.assertEqual(abl.draw_max_ply, 150)

    def test_run_selfplay_scripts_handle_startposes_and_exit_codes(self):
        sh = (REPO_ROOT / "katagomo/scripts/run_selfplay.sh").read_text(encoding="utf-8")
        self.assertIn("STARTPOSES_DIR", sh)
        self.assertIn("PIPESTATUS[0]", sh)
        self.assertNotIn("|| true", sh)
        chg = (REPO_ROOT / "katagomo/scripts/run_selfplay_canhazgpu.sh").read_text(encoding="utf-8")
        self.assertIn('bash "$SCRIPT_DIR/run_selfplay.sh"', chg)


if __name__ == "__main__":
    unittest.main()
