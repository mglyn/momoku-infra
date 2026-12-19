#!/usr/bin/env python3
"""Unit tests for frozen presets, fail-closed provenance guards, and pre-drift datagen standards."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "datagen") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "datagen"))

import momoku_ab_datagen as ab_dg  # noqa: E402
import provenance as prov  # noqa: E402

VALID_OPENING_SGF = "(;GM[4]SZ[15];B[hh];W[hg];B[ih])\n"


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


def _make_valid_openings_dir(parent: Path, name: str = "openings") -> Path:
    d = parent / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "sample_swap1.sgf").write_text(VALID_OPENING_SGF, encoding="utf-8")
    return d


class TestPresetsAndProvenance(unittest.TestCase):
    def test_baseline_preset_matches_gold_cfg_ab_defaults_and_frozen_specs(self):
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
        self.assertEqual(parsed["startPosesProb"], "0.50")
        self.assertEqual(parsed["startPosesLoadProb"], "1.0")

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

        # Freeze verified 15M dataset & 7 official training rules inside baseline preset
        ds = preset["dataset"]
        self.assertEqual(ds["total_rows"], 15000000)
        self.assertEqual(ds["mcts_rows"], 7500000)
        self.assertEqual(ds["ab_rows"], 7500000)
        self.assertAlmostEqual(ds["kd_alpha"], 0.75)
        self.assertAlmostEqual(ds["ab_cp_temp"], 200.0)
        self.assertTrue(ds["dynamic_value_lambda"])
        self.assertTrue(ds["no_hard_d4_dedup"])
        self.assertFalse(ds["hard_mate_override"])

        tr = preset["train"]
        self.assertEqual(tr["stage1"]["batch_size"], 2048)
        self.assertEqual(tr["stage1"]["iterations"], 400000)
        self.assertAlmostEqual(tr["stage1"]["ema_decay"], 0.9999)
        self.assertEqual(tr["stage1"]["lr_scheduler_type"], "step")
        self.assertEqual(tr["stage2"]["batch_size"], 8192)
        self.assertEqual(tr["stage2"]["iterations"], 40000)
        self.assertAlmostEqual(tr["stage2"]["ema_decay"], 0.9999)
        self.assertIs(tr["stage2"]["rotation_trick"], False)

    def test_mcts_policy_init_v2_preset_matches_v2_cfg_and_forbids_sgf_startposes(self):
        preset, _, _ = prov.load_preset("mcts_policy_init_v2", repo_root=REPO_ROOT)
        v2_cfg = REPO_ROOT / preset["mcts"]["config"]
        parsed = prov.validate_katago_cfg_against_preset(v2_cfg, preset)
        self.assertEqual(parsed["maxMovesPerGame"], "225")
        self.assertEqual(parsed["cheapSearchProb"], "0.75")
        self.assertEqual(parsed["earlyDrawProbSelfplay"], "0.90")

        # Uncommenting optional SGF startposes under pure policy-init preset must fail closed (R2-02)
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            openings = _make_valid_openings_dir(tdp)
            v2_with_sgf = tdp / "v2_with_sgf.cfg"
            v2_with_sgf.write_text(
                v2_cfg.read_text(encoding="utf-8")
                + f"\nstartPosesFromSgfDir = {openings}\nstartPosesProb = 0.35\n",
                encoding="utf-8",
            )
            with self.assertRaises(prov.ProvenanceError) as ctx:
                prov.validate_katago_cfg_against_preset(v2_with_sgf, preset)
            self.assertIn("forbids external SGF startposes", str(ctx.exception))

    def test_rejects_drifted_katago_cfg_and_missing_or_empty_sgf_pool(self):
        preset, _, _ = prov.load_preset("official_15m_baseline", repo_root=REPO_ROOT)
        gold_txt = (REPO_ROOT / preset["mcts"]["config"]).read_text(encoding="utf-8")

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            openings = _make_valid_openings_dir(tdp)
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

            # 3. Missing startPosesFromSgfDir, empty dir, or startPosesLoadProb=0 must fail closed (R1-03)
            missing_dir_cfg = tdp / "missing_dir.cfg"
            missing_dir_cfg.write_text(
                "\n".join(ln for ln in valid_txt.splitlines() if not ln.startswith("startPosesFromSgfDir")),
                encoding="utf-8",
            )
            with self.assertRaises(prov.ProvenanceError) as ctx_miss:
                prov.validate_katago_cfg_against_preset(missing_dir_cfg, preset)
            self.assertIn("startPosesFromSgfDir", str(ctx_miss.exception))

            empty_dir = tdp / "empty_openings"
            empty_dir.mkdir()
            empty_cfg = tdp / "empty.cfg"
            empty_cfg.write_text(gold_txt.replace("/path/to/startposes_gold_superset_100k", str(empty_dir)), encoding="utf-8")
            with self.assertRaises(prov.ProvenanceError) as ctx_empty:
                prov.validate_katago_cfg_against_preset(empty_cfg, preset)
            self.assertIn("0 .sgf files", str(ctx_empty.exception))

            zero_load_cfg = tdp / "zero_load.cfg"
            zero_load_cfg.write_text(valid_txt.replace("startPosesLoadProb = 1.0", "startPosesLoadProb = 0.0"), encoding="utf-8")
            with self.assertRaises(prov.ProvenanceError) as ctx_zl:
                prov.validate_katago_cfg_against_preset(zero_load_cfg, preset)
            self.assertIn("startPosesLoadProb", str(ctx_zl.exception))

    def test_ab_override_single_variable_cap_unknown_key_and_real_main_entrypoint(self):
        preset, _, _ = prov.load_preset("official_15m_baseline", repo_root=REPO_ROOT)

        # Single-variable override succeeds; multi-variable override fails closed (R1-06)
        one_diff = dict(preset["ab"])
        one_diff["nodes"] = 100000
        with self.assertRaises(prov.ProvenanceError):
            prov.validate_ab_args_against_preset(one_diff, preset, allow_override=False)
        overrides = prov.validate_ab_args_against_preset(one_diff, preset, allow_override=True)
        self.assertEqual(overrides, {"nodes": {"expected": 50000, "actual": 100000}})

        two_diff = dict(preset["ab"])
        two_diff["nodes"] = 25000
        two_diff["draw_max_ply"] = 95
        with self.assertRaises(prov.ProvenanceError) as ctx_multi:
            prov.validate_ab_args_against_preset(two_diff, preset, allow_override=True)
        self.assertIn("at most 1 single-variable override", str(ctx_multi.exception))

        # Unknown preset AB key fails closed instead of silently skipping
        bad_preset = {"preset_name": "bad", "ab": {**preset["ab"], "nonexistent_flag": 123}}
        with self.assertRaises(prov.ProvenanceError) as ctx_unk:
            prov.validate_ab_args_against_preset(dict(preset["ab"]), bad_preset)
        self.assertIn("unrecognized AB parameter", str(ctx_unk.exception))

        # Real momoku_ab_datagen.main() entrypoint test (catches missing imports like R1-01!)
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            argv = [
                "momoku_ab_datagen.py",
                "--preset", "official_15m_baseline",
                "--engine", str(tdp / "momoku"),
                "--openings-dir", str(tdp / "openings"),
                "--official-weight", str(tdp / "w.bin.lz4"),
                "--output-dir", str(tdp / "out"),
                "--nodes", "25000",
            ]
            with mock.patch.object(sys, "argv", argv):
                with self.assertRaises(prov.ProvenanceError) as ctx_main:
                    ab_dg.main()
            self.assertIn("--nodes", str(ctx_main.exception))
            self.assertFalse((tdp / "out").exists())

            # R2-01 regression: --overwrite with non-target nested .npz must reject BEFORE deleting AB shards!
            ab_out = tdp / "ab_out"
            ab_out.mkdir()
            ab_shard = ab_out / "w00_s0000.jsonl.gz"
            ab_shard.write_bytes(b"keep-me")
            (ab_out / "relabeled").mkdir()
            nested_npz = ab_out / "relabeled" / "batch001.npz"
            nested_npz.write_bytes(b"relabeled-npz")
            fake_eng = tdp / "momoku_eng"
            fake_eng.write_bytes(b"eng")
            fake_w = tdp / "off.bin.lz4"
            fake_w.write_bytes(b"weights")
            argv_ow = [
                "momoku_ab_datagen.py",
                "--preset", "official_15m_baseline",
                "--allow-dirty",
                "--overwrite",
                "--engine", str(fake_eng),
                "--openings-dir", str(tdp / "openings"),
                "--official-weight", str(fake_w),
                "--output-dir", str(ab_out),
            ]
            with mock.patch.object(sys, "argv", argv_ow):
                with self.assertRaises(prov.ProvenanceError) as ctx_ow:
                    ab_dg.main()
            self.assertIn("relabeled", str(ctx_ow.exception))
            # Original AB shard and nested npz MUST remain untouched
            self.assertTrue(ab_shard.is_file())
            self.assertTrue(nested_npz.is_file())

    def test_role_keyed_model_hashes_and_classical_tokens(self):
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            d1, d2 = tdp / "run1", tdp / "run2"
            d1.mkdir()
            d2.mkdir()
            w1 = d1 / "model.bin.lz4"
            w2 = d2 / "model.bin.lz4"
            w1.write_bytes(b"official-weights")
            w2.write_bytes(b"candidate-weights")

            # Role-keyed mapping avoids basename collision (R1-04)
            hashes = prov.collect_model_hashes({"official": w1, "cand": w2})
            self.assertEqual(set(hashes.keys()), {"official", "cand"})
            self.assertNotEqual(hashes["official"], hashes["cand"])

            # Sequence with duplicate basename fails closed rather than silently overwriting
            with self.assertRaises(prov.ProvenanceError):
                prov.collect_model_hashes([w1, w2])

            # Classical tokens allowed only when allow_classical=True (R1-07)
            with self.assertRaises(prov.ProvenanceError):
                prov.collect_model_hashes({"official": "<internal>"}, allow_classical=False)
            c_hashes = prov.collect_model_hashes({"official": "<internal>", "cand": ""}, allow_classical=True)
            self.assertEqual(c_hashes["official"], "classical:<internal>")
            self.assertEqual(c_hashes["cand"], "classical:<empty>")

    def test_git_guard_unmanifested_shards_dirty_history_and_concurrent_lock(self):
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            repo = _init_temp_git_repo(tdp)
            eng = tdp / "katago"
            eng.write_bytes(b"fake-katago-binary")
            models_dir = tdp / "models"
            models_dir.mkdir()
            (models_dir / "b24.bin.gz").write_bytes(b"fake-b24-model")

            # 1. Pre-existing unmanifested shards MUST be rejected (R1-02)
            legacy_dir = tdp / "legacy_out"
            (legacy_dir / "b24" / "tdata").mkdir(parents=True)
            (legacy_dir / "b24" / "tdata" / "old_110ply.npz").write_bytes(b"old")
            with self.assertRaises(prov.ProvenanceError) as ctx_leg:
                prov.write_run_manifest(
                    legacy_dir,
                    kind="mcts_selfplay",
                    preset_name="official_15m_baseline",
                    preset_sha256="a" * 64,
                    config_sha256="b" * 64,
                    engine_path=eng,
                    model_paths=[models_dir],
                    params={"cheapSearchProb": 0.75},
                    require_clean_git=True,
                    repo_root=repo,
                )
            self.assertIn("unmanifested data shards", str(ctx_leg.exception))

            # --overwrite-manifest also refused while data shards still exist
            with self.assertRaises(prov.ProvenanceError) as ctx_ow:
                prov.write_run_manifest(
                    legacy_dir,
                    kind="mcts_selfplay",
                    preset_name="official_15m_baseline",
                    preset_sha256="a" * 64,
                    config_sha256="b" * 64,
                    engine_path=eng,
                    model_paths=[models_dir],
                    params={"cheapSearchProb": 0.75},
                    require_clean_git=True,
                    repo_root=repo,
                    allow_overwrite=True,
                )
            self.assertIn("pre-existing data shards remain", str(ctx_ow.exception))

            # 2. Dirty initial run -> clean resume preserves original git_dirty=True (R1-05)
            out_dir = tdp / "out_dirty_then_clean"
            out_dir.mkdir()
            (out_dir / "selfplay.log").write_text("log only is allowed\n", encoding="utf-8")
            (repo / "README.md").write_text("dirty\n", encoding="utf-8")
            with self.assertRaises(prov.ProvenanceError):
                prov.git_provenance(repo_root=repo, require_clean=True)

            mp = prov.write_run_manifest(
                out_dir,
                kind="mcts_selfplay",
                preset_name="official_15m_baseline",
                preset_sha256="a" * 64,
                config_sha256="b" * 64,
                engine_path=eng,
                model_paths=[models_dir],
                params={"cheapSearchProb": 0.75, "maxMovesPerGame": 225},
                require_clean_git=False,
                repo_root=repo,
            )
            # Clean repo and resume cleanly
            subprocess.run(["git", "-C", str(repo), "add", "README.md"], check=True)
            subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "clean"], check=True)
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
            m_after = json.loads(mp.read_text(encoding="utf-8"))
            self.assertTrue(m_after["git"]["git_dirty"])
            self.assertEqual(len(m_after["resume_history"]), 1)
            self.assertFalse(m_after["resume_history"][0]["git"]["git_dirty"])

            # 3. Concurrent incompatible writers serialize via manifest lock -> exactly 1 succeeds, 1 fails (R1-09)
            race_dir = tdp / "race_out"
            results: list[str] = []
            barrier = threading.Barrier(2)

            def _worker(cfg_sha: str, prob: float) -> None:
                barrier.wait()
                try:
                    prov.write_run_manifest(
                        race_dir,
                        kind="mcts_selfplay",
                        preset_name="official_15m_baseline",
                        preset_sha256="a" * 64,
                        config_sha256=cfg_sha,
                        engine_path=eng,
                        model_paths=[models_dir],
                        params={"cheapSearchProb": prob},
                        require_clean_git=True,
                        repo_root=repo,
                    )
                    results.append("ok")
                except prov.ProvenanceError:
                    results.append("rejected")

            t1 = threading.Thread(target=_worker, args=("b" * 64, 0.75))
            t2 = threading.Thread(target=_worker, args=("c" * 64, 0.50))
            t1.start()
            t2.start()
            t1.join()
            t2.join()
            self.assertEqual(sorted(results), ["ok", "rejected"])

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

            openings = _make_valid_openings_dir(tdp)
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

        # Verify setup_katagomo.sh resolves NVCC_BIN consistently and checks libzip-dev / zlib1g-dev (R1-11)
        setup_txt = (REPO_ROOT / "katagomo" / "setup_katagomo.sh").read_text(encoding="utf-8")
        self.assertIn("libzip-dev", setup_txt)
        self.assertIn("zlib1g-dev", setup_txt)
        self.assertIn('NVCC_BIN="$(command -v nvcc)"', setup_txt)
        self.assertIn('-DCMAKE_CUDA_COMPILER="$NVCC_BIN"', setup_txt)


if __name__ == "__main__":
    unittest.main()
