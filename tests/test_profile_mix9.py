import gzip
import json
import tempfile
import unittest
from pathlib import Path

from training.scripts.profile_mix9 import prepare, summarize_events, summarize_run


class TestProfile(unittest.TestCase):
    def test_async_launch_is_linked_to_host_scope(self):
        events = [
            dict(ph="X", name="mix9/fwd", pid=1, tid=10, ts=0, dur=20),
            dict(ph="X", name="mix9/bwd", pid=1, tid=10, ts=20, dur=100),
            dict(ph="X", cat="cuda_runtime", pid=1, tid=10, ts=5, args={"correlation": 12}),
            dict(ph="X", cat="kernel", name="later", ts=50, dur=10, args={"correlation": 12}),
            dict(ph="X", cat="kernel", name="other", ts=30, dur=20),
            dict(ph="X", cat="cpu_op", pid=1, tid=12, ts=30, dur=50,
                 name="autograd::engine::evaluate_function: CompiledFunctionBackward"),
            dict(ph="X", cat="cuda_driver", pid=1, tid=12, ts=40, args={"correlation": 13}),
            dict(ph="X", cat="kernel", name="autograd", ts=130, dur=30, args={"correlation": 13}),
        ]
        self.assertEqual(summarize_events(events)["phase_kernels_ms"],
                         {"fwd": {"later": 0.01}, "bwd": {"autograd": 0.03}, "unattributed": {"other": 0.02}})

    def test_kernel_time_is_not_wall_time(self):
        events = [dict(ph="X", cat="kernel", name=name, ts=start, dur=ms * 1000)
                  for name, start, ms in (("A", 2000, 4), ("A", 0, 4), ("B", 9000, 2))]
        events += [dict(ph="X", cat="cpu_op", name="ignored", ts=0, dur=40000)]
        result = summarize_events(events)
        self.assertEqual(result["kernel_sum_ms"], 10)
        self.assertEqual(result["kernel_union_ms"], 8)
        self.assertEqual(result["kernel_span_ms"], 11)
        self.assertEqual(result["kernels"][0]["calls"], 2)
        self.assertEqual(result["kernels"][0]["fraction_of_sum"], 0.8)

    def test_exclude_warmup_and_traced_iterations(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p / "profile_trace").mkdir()
            with gzip.open(p / "profile_trace/test.json.gz", "wt") as f:
                json.dump({"traceEvents": []}, f)
            with (p / "training_log.jsonl").open("w") as f:
                for step, v in enumerate((90, 1, 2, 3, 90), 1):
                    print(json.dumps(dict(it=step*32, train_loss={}, running_stat={"prof/fwd_ms": v})), file=f)
            result = summarize_run(p)
            self.assertEqual(result["median_untraced"]["prof/fwd_ms"], 2)
            self.assertIn("CUPTI", result["warning"])

    def test_isolated_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            cfg = p / "base.yaml"
            cfg.write_text("model_type: mix9s\nrundir: original\nval_datas: [test]\n")
            ema = p / "ema.pt"
            ema.touch()
            prof = prepare(cfg, ema, p / "probe")
            self.assertNotIn("val_datas", prof)
            self.assertIn("original", cfg.read_text())
            self.assertEqual(prof["rundir"], str(p / "probe"))
