import unittest

from eval.paired_weights import cluster, evaluate, paired


class PairedWeightsTest(unittest.TestCase):
    def test_related_plies_are_one_cluster(self):
        groups = [cluster({"id": name}) for name in
                  ["mid_g12_b_15", "end_g12_w_50", "op_stc_0002",
                   "stc-1234-book_black_base_12", "stc-1234-book_white_cand_18"]]
        self.assertEqual(groups[0], groups[1])
        self.assertEqual(groups[3], groups[4])
        self.assertEqual(len(set(groups)), 3)
        with self.assertRaises(ValueError):
            cluster({"id": "missing"})

    def test_cluster_se(self):
        r = paired([0]*4, [1, 1, -1, -1], ["a", "a", "b", "b"])
        self.assertEqual(r["delta"], 0)
        self.assertEqual(r["cluster_se"], 1.)
        self.assertEqual(r["positive"], 2)
        self.assertEqual(r["negative"], 2)
        self.assertNotIn("approx95", paired([0], [1], ["a"]))
        with self.assertRaises(ValueError):
            paired([0], [1, 2], ["a"])

    def test_metric_direction(self):
        row = dict(id="mid_g1_w_14", bucket="mid", oracle_wdl_stm=[1, 0, 0],
                   oracle_mcts_policy=[["7,8", 1.]])
        a = dict(wdl=[0, 1, 0], policy=[("2,1", .7), ("7,8", .2)])
        b = dict(wdl=[1, 0, 0], policy=[("7,8", .8), ("2,1", .1)])
        r = evaluate([row], [a], [b])["all"]
        self.assertEqual(r["mse"]["delta"], -.25)
        self.assertEqual(r["top1"]["delta"], 1)
        self.assertEqual(r["top3"]["delta"], 0)
        self.assertEqual(r["changed_top1"], 1)
