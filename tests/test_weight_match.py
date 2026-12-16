import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from eval import weight_match as wm


class TestWeightMatch(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.p = Path(temp.name)
        self.files = [self.p / f for f in ("engine", "base", "cand")]
        for path in self.files:
            path.write_bytes(path.name.encode())
        self.hashes = wm.identities(*self.files)

    def test_check_settings(self):
        book = self.p / "book"
        book.write_text("test")
        r = dict(self.hashes, games_sha256="test", time_forfeits=0, run_errors=[],
                 mode="clock", preset="stc", tc="10+0.1", rule="freestyle",
                 openings_sha256=wm.digest(book), nnue_sha256=self.hashes["base_NNUEFile_sha256"],
                 workers=2, planned_pairs=10000, elo0=0, elo1=8, alpha=.05, beta=.05,
                 sprt={"status": "H1_ACCEPTED"}, tc_ms=[5000, 50], reference_nps=218000,
                 nps_probe={"concurrency": 2, "median_nps": 436000})
        for side in ("base", "cand"):
            r[side + "_NNUEFile"] = side
            r[side + "_options"] = dict(Threads=1, Hash=32, NNUEFile=side)
        (self.p / "audit.json").write_text(json.dumps(dict(games_sha256="test", status="PASS")))
        report = self.p / "report.json"
        report.write_text(json.dumps(r))
        self.assertEqual(wm.check_result(self.p, "stc", book, self.hashes, 2), "H1_ACCEPTED")
        for change in (dict(mode="nodes"), dict(cand_NNUEFile_sha256="changed"),
                       dict(tc_ms=[5000, 500]), dict(time_forfeits=1), dict(games_sha256="other"),
                       dict(cand_options=dict(r["cand_options"], PolicyLmrMax=0))):
            report.write_text(json.dumps({**r, **change}))
            with self.assertRaises(ValueError):
                wm.check_result(self.p, "stc", book, self.hashes, 2)

    @patch("eval.weight_match.os.cpu_count", return_value=64)
    @patch("eval.weight_match.subprocess.run")
    @patch("eval.weight_match.check_result")
    def test_only_accepted_stc_starts_ltc(self, check, command, _):
        for decision in ("H0_REJECTED", "INCONCLUSIVE", "H1_ACCEPTED"):
            command.reset_mock()
            check.return_value = decision
            wm.run(self.p, *self.files, self.p / decision, 1)
            args = [c.args[0] for c in command.call_args_list]
            self.assertIn("--no-write", args[1])
            self.assertEqual(len(args), 4 if decision == "H1_ACCEPTED" else 2)
            if len(args) == 4:
                self.assertIn("ltc", args[2])
                self.assertTrue(any(a.endswith("ltc_validate_256.json") for a in args[2]))
        with self.assertRaises(FileExistsError):
            wm.run(self.p, *self.files, self.p / "H1_ACCEPTED", 1)
        with self.assertRaises(ValueError):
            wm.run(self.p, *self.files, self.p / "oversubscribed", 33)
