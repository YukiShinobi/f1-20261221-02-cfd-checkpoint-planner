import json
from pathlib import Path
import random
import subprocess
import sys
import unittest

from planner import history, replay, study, unique, validate


def load(name):
    return json.loads(Path(name + ".json").read_bytes())


def trace(*outages, horizon=100):
    return dict(id="test", outages=list(outages), horizon_s=horizon, weight=1)


def tick_model(job, row, interval):
    """Slow independent reference. Advance the machine one wall-clock second at a time."""
    offline = {s for a, b in row["outages"] for s in range(a, b)}
    saved = work = writing = wait = 0
    compute = io = down = recovery = lost = complete = partial = 0
    started = False
    finish = None
    for t in range(row["horizon_s"]):
        if t in offline:
            down += 1
            lost += work - saved
            work = saved
            if writing:
                partial += 1
                writing = 0
            if started:
                wait = job["restart_s"] + (job["restore_s"] if saved else 0)
        elif wait:
            recovery += 1
            wait -= 1
        elif interval and work - saved == interval:
            io += 1
            writing += 1
            if writing == job["write_s"]:
                saved = work
                complete += 1
                writing = 0
        else:
            started = True
            compute += 1
            work += 1
            if work == job["compute_s"]:
                finish = t + 1
                break
    return dict(finish_s=finish, compute_s=compute, lost_s=lost, write_s=io,
                down_s=down, recovery_s=recovery, checkpoints=complete,
                partial_writes=partial + int(bool(writing)))


class Planner(unittest.TestCase):
    def setUp(self):
        self.job = dict(compute_s=10, write_s=2, restart_s=1, restore_s=3,
                        intervals_s=[5], checkpoint_mib=50)

    def test_normalize_history(self):
        raw = trace([12, 20], [3, 6], [6, 10], [7, 9])
        self.assertEqual(history([raw])["test"]["outages"], [[3, 10], [12, 20]])
        self.assertEqual(raw["outages"][0], [12, 20])

    def test_completion_wins_tie(self):
        self.assertEqual(replay(self.job, trace([12, 15]), 5)["finish_s"], 12)
        r = replay(self.job, trace([7, 9]), 5)
        self.assertEqual((r["finish_s"], r["lost_s"], r["recovery_s"]), (18, 0, 4))

    def test_interrupted_write_costs(self):
        r = replay(self.job, trace([6, 9]), 5)
        self.assertEqual((r["finish_s"], r["partial_writes"], r["lost_s"]), (22, 1, 5))
        self.assertEqual(r["charged_mib"], 100)
        self.assertEqual(r["write_s"], 3)

    def test_interrupted_restore_restarts(self):
        r = replay(self.job, trace([8, 10], [12, 13]), 5, explain=True)
        self.assertEqual(r["events"][1]["phase"], "recovery")
        self.assertEqual(r["recovery_s"], 6)
        self.assertEqual(r["finish_s"], 22)

    def test_deadline_and_write_boundaries(self):
        good = study(dict(self.job, deadline_s=12, write_budget_mib=50), [trace()])
        self.assertFalse(good["policies"][1]["blocked"])
        bad = study(dict(self.job, deadline_s=11, write_budget_mib=49), [trace()])
        self.assertEqual(bad["policies"][1]["blocked"], {"test": ["deadline", "writes"]})
        self.assertEqual(bad["recommended_interval_s"]["mean_s"], 0)

    def test_no_extrapolation(self):
        r = study(self.job, [trace(horizon=9)])
        self.assertIsNone(r["recommended_interval_s"]["mean_s"])
        self.assertIsNone(r["policies"][0]["mean_s"])
        self.assertEqual(r["policies"][1]["blocked"], {"test": ["incomplete"]})

    def test_tradeoff_and_no_checkpoint_savings(self):
        r = study(load("job"), load("history"))
        self.assertEqual(r["recommended_interval_s"], dict(mean_s=400, worst_s=150))
        fast = next(p for p in r["policies"] if p["interval_s"] == 400)
        self.assertEqual(fast["runs"]["quiet"]["saved_vs_no_checkpoint_s"], -40)
        self.assertEqual(fast["worst_s"], 1470)

    def test_holdout_does_not_influence_selection(self):
        a = study(load("job"), load("history"))
        b = study(load("job"), load("history"), load("unseen"))
        self.assertEqual(a["recommended_interval_s"], b["recommended_interval_s"])
        self.assertEqual(b["validation"]["checks"]["mean_s"]["regret_s"], 200)
        self.assertEqual(b["validation"]["checks"]["worst_s"]["regret_s"], 20)
        with self.assertRaises(ValueError):
            study(self.job, [trace()], [trace()])

    def test_failed_holdout_has_no_regret_estimate(self):
        r = study(self.job, [trace()], [dict(trace(horizon=5), id="short")])
        self.assertIsNone(r["validation"]["checks"]["mean_s"]["regret_s"])

    def test_reject_bad_data(self):
        for row in [trace([5, 3]), trace([3, 101]), dict(trace(), weight=True), trace([1.2, 2])]:
            with self.assertRaises(ValueError):
                history([row])
        for values in [[0], [5, 5], [False], [10]]:
            with self.assertRaises(ValueError):
                validate(dict(self.job, intervals_s=values))
        with self.assertRaises(ValueError):
            json.loads('{"x":1,"x":2}', object_pairs_hook=unique)

    def test_many_traces_match_tick_model(self):
        rng = random.Random(417)
        for i in range(2000):
            job = dict(self.job, compute_s=rng.randrange(2, 45), write_s=rng.randrange(1, 6),
                       restart_s=rng.randrange(5), restore_s=rng.randrange(6))
            horizon = rng.randrange(1, 100)
            outages = [sorted(rng.sample(range(horizon + 1), 2)) for _ in range(rng.randrange(6))]
            row = trace(*outages, horizon=horizon)
            interval = rng.randrange(job["compute_s"])
            expected = tick_model(job, row, interval)
            actual = replay(job, history([row])["test"], interval)
            self.assertEqual({k: actual[k] for k in expected}, expected, (i, job, row, interval))

    def test_cli(self):
        args = [sys.executable, "planner.py", "job.json", "history.json", "--holdout", "unseen.json"]
        r = json.loads(subprocess.check_output(args + ["--explain", "repeated", "200"]))
        self.assertEqual(len(r["sha256"]), 3)
        self.assertEqual(r["detail"]["events"][2]["phase"], "write")
        self.assertIn("Lowest mean = 400s", subprocess.check_output(args + ["--summary"], text=True))
