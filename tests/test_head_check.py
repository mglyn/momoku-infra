import copy
import unittest

from eval.head_check import check_predictions


class TestHeadCheck(unittest.TestCase):
    def setUp(self):
        self.pred = {}
        for arm in ("base", "value", "policy", "both"):
            v = arm in ("value", "both")
            p = arm in ("policy", "both")
            self.pred[arm] = [dict(cp=12 if v else 0,
                wdl=[.6,.1,.3] if v else [.5,0,.5], policy=[("1,1",.6 if p else .4)])]

    def test_disjoint(self):
        check_predictions(self.pred, 1)
        for arm in self.pred:
            for field in self.pred[arm][0]:
                changed = copy.deepcopy(self.pred)
                changed[arm][0][field] = None
                with self.assertRaises(ValueError):
                    check_predictions(changed, 1)

    def test_mismatch(self):
        with self.assertRaises(ValueError):
            check_predictions(self.pred, 2)
