import argparse
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import yaml

from training.models.mix9.__main__ import launch, recipe


class Mix9PackageTests(unittest.TestCase):
    def test_presets(self):
        for profile, backend, triton in [("5090", "graph", False), ("5090dv2", "graph-fused", True)]:
            settings, (s1, s2) = recipe(profile, "full", None, None, Path("data"), Path("output"))
            self.assertEqual(settings["backend"], backend)
            self.assertEqual(s2["model_args"]["accelerated_search"], triton)
            self.assertNotIn("accelerated_search", s1["model_args"])
            self.assertEqual([s1["iterations"], s2["iterations"]], [192000, 56000])
            self.assertEqual(s1["train_datas"], s2["train_datas"])
            self.assertEqual(s1["batch_size"], s2["batch_size"])

    def test_ablation_overrides(self):
        settings, configs = recipe("5090dv2", "screen", "table", "keops", Path("a"), Path("b"))
        self.assertEqual(settings["backend"], "table")
        self.assertFalse(configs[1]["model_args"]["accelerated_search"])
        self.assertEqual([c["iterations"] for c in configs], [4096, 1024])

    @patch("training.models.mix9.__main__.verify_trainer")
    @patch("training.models.mix9.__main__.subprocess.run")
    def test_launcher_isolates_and_validates_resume(self, run, verify):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            acc = p / ".venv/bin/accelerate"
            acc.parent.mkdir(parents=True)
            acc.touch()
            args = argparse.Namespace(trainer=p, action="train", data=p, profile="5090dv2",
                                      mode="pilot", backend=None, vq=None, resume=False, output=p/"run")
            with self.assertRaisesRegex(ValueError, "No shards"):
                launch(args)
            for group in ("mcts_v5", "mcts_inc", "ab_w1", "ab_w2", "vdata_mcts", "vdata_ab"):
                (p/group).mkdir()
                (p/group/"sample.npz").touch()
            weight = args.output / "model.bin.lz4"
            run.side_effect = lambda *a, **kw: weight.write_bytes(b"model")
            launch(args)
            env = run.call_args.kwargs["env"]
            self.assertEqual((env["MOMOKU_FUSE_LINES"], env["MOMOKU_GRAPH_LINES"]), ("1", "1"))
            self.assertEqual(env["RESUME_STAGE2"], "0")
            self.assertEqual(json.loads((args.output/"recipe.json").read_text())["mode"], "pilot")
            self.assertEqual(yaml.safe_load((args.output/"stage2.yaml").read_text())["iterations"], 256)
            with self.assertRaises(FileExistsError):
                launch(args)
            args.resume = True
            with self.assertRaises(ValueError):
                launch(args)
            weight.unlink()
            args.profile = "5090"
            with self.assertRaises(ValueError):
                launch(args)
            args.profile = "5090dv2"
            launch(args)
            self.assertEqual(run.call_args.kwargs["env"]["RESUME_STAGE2"], "1")
            self.assertEqual(run.call_count, 2)
