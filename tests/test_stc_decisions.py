import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from eval.stc_decisions import canonical, decisions, read_pairs


class DecisionTest(unittest.TestCase):
    def test_color_transpositions_and_rotations(self):
        path = ["1,2", "3,4", "5,6"]
        self.assertEqual(canonical(path), canonical(["8,5", "10,3", "12,1"]))
        self.assertNotEqual(canonical(path), canonical(["3,4", "1,2", "5,6"]))

    def test_role_and_ply_alignment(self):
        moves = [f"{i % 15},{i // 15}" for i in range(30)]
        game = {"moves": moves, "opening_plies": 5, "search": [{"score": 0} for _ in moves[5:]]}
        pair = {"opening_id": "stc-1", "game_cand_black": game, "game_cand_white": game}
        rows = list(decisions([pair], set()))
        self.assertEqual(len(rows), len({canonical(r["moves"]) for r in rows}))
        for r in rows:
            index = len(r["moves"])
            self.assertEqual(moves[index], r["played"])
            self.assertEqual(index % 2 == 0, ("_black_" in r["id"]) == ("cand" in r["bucket"]))
        self.assertEqual(rows, list(decisions([pair], set())))
        game["search"][8]["score"] = 300
        extra = [r for r in decisions([pair], set()) if r["bucket"].startswith("swing")]
        self.assertEqual([r["drop_cp"] for r in extra], [300])

    def test_refuse_holdout_or_tampered_log(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            meta = dict(preset="ltc", mode="clock", rule="freestyle", tc="10+0.1",
                        openings="stc_tune_256.json", games_sha256=hashlib.sha256(b"").hexdigest())
            (d / "report.json").write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError, "STC"):
                list(read_pairs(d))
            meta["preset"] = "stc"
            (d / "report.json").write_text(json.dumps(meta))
            (d / "audit.json").write_text(json.dumps(dict(status="PASS", games_sha256=meta["games_sha256"])))
            (d / "games.jsonl").write_text("changed")
            with self.assertRaisesRegex(ValueError, "changed"):
                list(read_pairs(d))
