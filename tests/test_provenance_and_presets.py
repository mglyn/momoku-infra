#!/usr/bin/env python3
"""Unit tests for frozen presets, fail-closed provenance guards, and pre-drift datagen standards."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "datagen") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "datagen"))

import momoku_ab_datagen as ab_dg  # noqa: E402
import provenance as prov  # noqa: E402


def _init_temp_git_repo(tmp_dir: Path) -> Path:
    repo = tmp_dir / "repo"
    repo.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "-C", str(repo), "init", "-q"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.email", "test@example.com"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "Test"], check=True)
    (repo / "README.md").write_text("clean\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "README.md"], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "init"], check=True)
    return repo


class TestPresetsAndProvenance(unittest.TestCase):
    def test_baseline_preset_matches_gold_cfg_and_ab_defaults(self):
        preset, path, sha = prov.load_preset("official_15m_baseline", repo_root=REPO_ROOT)
        self.assertTrue(path.is_file())
        self.assertEqual(len(sha), 64)
        self.assertEqual(preset["preset_name"], "official_15m_baseline")

        gold_cfg = REPO_ROOT / preset["mcts"]["config"]
        parsed = prov.validate_katago_cfg_against_preset(
            gold_cfg, preset, allow_placeholder_paths=True
        )
        # Verify dfffcb1^ long-endgame values & KataGo 0.75 cheapSearchProb are restored
        self.assertEqual(parsed["maxMovesPerGame"], "225")
        self.assertEqual(parsed["cheapSearchProb"], "0.75")
        self.assertEqual(parsed["maxVisits"], "400")
        self.assertEqual(parsed["cheapSearchVisits"], "100")
        self.assertEqual(parsed["cheapSearchTargetWeight"], "0.0")
        self.assertEqual(parsed["earlyDrawThreshold"], "0.95")
        self.assertEqual(parsed["earlyDrawConsecTurns"], "8")
        self.assertEqual(parsed["earlyDrawProbSelfplay"], "0.75")

        # Verify momoku_ab_datagen defaults match preset exactly (50k nodes, 100/8/20/150/185)
        ap = ab_dg.build_arg_parser()
        args = ap.parse_args(
            [
                "--engine", "/tmp/eng",
                "--openings-dir", "/tmp/op",
                "--official-weight", "/tmp/w.bin.lz4",
                "--output-dir", "/tmp/out",
            ]
        )
        overrides = prov.validate_ab_args_against_preset(vars(args), preset, allow_override=False)
        self.assertEqual(overrides, {})
        self.assertEqual(args.nodes, 50000)
        self.assertEqual(args.draw_min_ply, 100)
        self.assertEqual(args.draw_consec, 8)
        self.assertEqual(args.draw_max_cp, 20)
        self.assertEqual(args.draw_max_ply, 150)
        self.assertEqual(args.draw_grace_max_ply, 185)

    def test_rejects_drifted_katago_cfg(self):
        preset, _, _ = prov.load_preset("official_15m_baseline", repo_root=REPO_ROOT)
        gold_txt = (REPO_ROOT / preset["mcts"]["config"]).read_text(encoding="utf-8")

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            openings = tdp / "openings"
            openings.mkdir()
            valid_txt = gold_txt.replace("/path/to/startposes_gold_superset_100k", str(openings))
            valid_cfg = tdp / "valid.cfg"
            valid_cfg.write_text(valid_txt, encoding="utf-8")
            prov.validate_katago_cfg_against_preset(valid_cfg, preset)

            # 1. cheapSearchProb drift (0.75 -> 0.50) must fail closed
            c50_cfg = tdp / "c50.cfg"
            c50_cfg.write_text(valid_txt.replace("cheapSearchProb = 0.75", "cheapSearchProb = 0.50"), encoding="utf-8")
            with self.assertRaises(prov.ProvenanceError) as ctx:
                prov.validate_katago_cfg_against_preset(c50_cfg, preset)
            self.assertIn("cheapSearchProb", str(ctx.exception))

            # 2. dfffcb1 short-endgame drift (225 -> 110, earlyDraw 0.75 -> 0.92) must fail closed
            short_cfg = tdp / "short.cfg"
            short_cfg.write_text(
                valid_txt.replace("maxMovesPerGame = 225", "maxMovesPerGame = 110")
                .replace("earlyDrawProbSelfplay = 0.75", "earlyDrawProbSelfplay = 0.92"),
                encoding="utf-8",
            )
            with self.assertRaises(prov.ProvenanceError) as ctx2:
                prov.validate_katago_cfg_against_preset(short_cfg, preset)
            self.assertIn("maxMovesPerGame", str(ctx2.exception))
            self.assertIn("earlyDrawProbSelfplay", str(ctx2.exception))

            # 3. Placeholder startPosesFromSgfDir must fail closed unless explicitly allowed
            ph_cfg = tdp / "placeholder.cfg"
            ph_cfg.write_text(gold_txt, encoding="utf-8")
            with self.assertRaises(prov.ProvenanceError) as ctx3:
                prov.validate_katago_cfg_against_preset(ph_cfg, preset, allow_placeholder_paths=False)
            self.assertIn("startPosesFromSgfDir", str(ctx3.exception))

    def test_rejects_drifted_ab_args_unless_explicit_override(self):
        preset, _, _ = prov.load_preset("official_15m_baseline", repo_root=REPO_ROOT)
        drifted = dict(preset["ab"])
        drifted["nodes"] = 25000
        drifted["draw_max_ply"] = 95

        with self.assertRaises(prov.ProvenanceError) as ctx:
            prov.validate_ab_args_against_preset(drifted, preset, allow_override=False)
        self.assertIn("--nodes", str(ctx.exception))
        self.assertIn("--draw-max-ply", str(ctx.exception))

        overrides = prov.validate_ab_args_against_preset(drifted, preset, allow_override=True)
        self.assertEqual(overrides["nodes"], {"expected": 50000, "actual": 25000})
        self.assertEqual(overrides["draw_max_ply"], {"expected": 150, "actual": 95})

    def test_git_clean_guard_and_manifest_immutability(self):
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            repo = _init_temp_git_repo(tdp)
            eng = tdp / "katago"
            eng.write_bytes(b"fake-katago-binary")
            models_dir = tdp / "models"
            models_dir.mkdir()
            (models_dir / "b24.bin.gz").write_bytes(b"fake-b24-model")
            out_dir = tdp / "out"

            # Clean repo passes and writes manifest
            mp = prov.write_run_manifest(
                out_dir,
                kind="mcts_selfplay",
                preset_name="official_15m_baseline",
                preset_sha256="a" * 64,
                config_sha256="b" * 64,
                engine_path=eng,
                model_paths=[models_dir],
                params={"cheapSearchProb": 0.75, "maxMovesPerGame": 225},
                require_clean_git=True,
                repo_root=repo,
            )
            self.assertTrue(mp.is_file())
            m1 = json.loads(mp.read_text(encoding="utf-8"))
            self.assertFalse(m1["git"]["git_dirty"])
            self.assertEqual(m1["params"]["cheapSearchProb"], 0.75)

            # Identical resume into same output_dir succeeds and appends resumed_at_utc
            prov.write_run_manifest(
                out_dir,
                kind="mcts_selfplay",
                preset_name="official_15m_baseline",
                preset_sha256="a" * 64,
                config_sha256="b" * 64,
                engine_path=eng,
                model_paths=[models_dir],
                params={"cheapSearchProb": 0.75, "maxMovesPerGame": 225},
                require_clean_git=True,
                repo_root=repo,
            )
            m2 = json.loads(mp.read_text(encoding="utf-8"))
            self.assertEqual(len(m2["resumed_at_utc"]), 1)

            # Mixing different config_sha256 or params into same output_dir fails closed
            with self.assertRaises(prov.ProvenanceError) as ctx:
                prov.write_run_manifest(
                    out_dir,
                    kind="mcts_selfplay",
                    preset_name="official_15m_baseline",
                    preset_sha256="a" * 64,
                    config_sha256="c" * 64,
                    engine_path=eng,
                    model_paths=[models_dir],
                    params={"cheapSearchProb": 0.50, "maxMovesPerGame": 225},
                    require_clean_git=True,
                    repo_root=repo,
                )
            self.assertIn("Refusing to mix incompatible runs", str(ctx.exception))

            # Dirty git tree fails closed when require_clean_git=True
            (repo / "README.md").write_text("dirty\n", encoding="utf-8")
            with self.assertRaises(prov.ProvenanceError) as ctx_dirty:
                prov.git_provenance(repo_root=repo, require_clean=True)
            self.assertIn("dirty git working tree", str(ctx_dirty.exception))

            # Explicit allow-dirty works and records git_dirty=True
            g_dirty = prov.git_provenance(repo_root=repo, require_clean=False)
            self.assertTrue(g_dirty["git_dirty"])

    def test_verify_selfplay_cli_and_setup_preflight(self):
        preset_src = REPO_ROOT / "presets" / "official_15m_baseline.yaml"
        gold_txt = (REPO_ROOT / "katagomo" / "configs" / "selfplay_f15_5090dv2_gold.cfg").read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            repo = _init_temp_git_repo(tdp)
            (repo / "presets").mkdir()
            (repo / "presets" / "official_15m_baseline.yaml").write_bytes(preset_src.read_bytes())
            subprocess.run(["git", "-C", str(repo), "add", "presets/official_15m_baseline.yaml"], check=True)
            subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "add preset"], check=True)

            openings = tdp / "openings"
            openings.mkdir()
            cfg = tdp / "gold.cfg"
            cfg.write_text(gold_txt.replace("/path/to/startposes_gold_superset_100k", str(openings)), encoding="utf-8")
            eng = tdp / "katago"
            eng.write_bytes(b"bin")
            models = tdp / "models"
            models.mkdir()
            (models / "b24.bin.gz").write_bytes(b"weights")
            out_dir = tdp / "out"

            rc = prov.main(
                [
                    "verify-selfplay",
                    "--preset", "official_15m_baseline",
                    "--config", str(cfg),
                    "--katago-bin", str(eng),
                    "--models-dir", str(models),
                    "--output-dir", str(out_dir),
                    "--repo-root", str(repo),
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue((out_dir / prov.MANIFEST_FILENAME).is_file())

            # Drifted cfg returns non-zero exit code 2
            bad_cfg = tdp / "bad.cfg"
            bad_cfg.write_text(cfg.read_text(encoding="utf-8").replace("cheapSearchProb = 0.75", "cheapSearchProb = 0.50"), encoding="utf-8")
            rc_bad = prov.main(
                [
                    "verify-selfplay",
                    "--preset", "official_15m_baseline",
                    "--config", str(bad_cfg),
                    "--katago-bin", str(eng),
                    "--models-dir", str(models),
                    "--output-dir", str(tdp / "out2"),
                    "--repo-root", str(repo),
                ]
            )
            self.assertEqual(rc_bad, 2)
            self.assertFalse((tdp / "out2" / prov.MANIFEST_FILENAME).exists())

        # Verify setup_katagomo.sh includes fail-fast libzip-dev / zlib1g-dev preflight
        setup_txt = (REPO_ROOT / "katagomo" / "setup_katagomo.sh").read_text(encoding="utf-8")
        self.assertIn("libzip-dev", setup_txt)
        self.assertIn("zlib1g-dev", setup_txt)


if __name__ == "__main__":
    unittest.main()
