"""Compare CFD checkpoint policies on finite, job-relative outage histories."""
import argparse
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import re


def integer(x, low=0, high=10**9):
    if type(x) is not int or not low <= x <= high:
        raise ValueError(f"expected an integer in {low}..{high}")
    return x


def validate(job):
    required = {"compute_s", "write_s", "restart_s", "restore_s",
                "checkpoint_mib", "intervals_s"}
    if (not isinstance(job, dict) or not required <= job.keys()
            or job.keys() - required - {"deadline_s", "write_budget_mib"}):
        raise ValueError("check job fields")
    for k, v in job.items():
        if k != "intervals_s":
            integer(v, 0 if k in ("restart_s", "restore_s", "write_budget_mib") else 1)
    choices = job["intervals_s"]
    if not isinstance(choices, list) or not 1 <= len(choices) <= 100:
        raise ValueError("list 1–100 candidate intervals")
    for interval in choices:
        integer(interval, 1, job["compute_s"] - 1)
    if len(set(choices)) != len(choices):
        raise ValueError("duplicate checkpoint interval")
    return [0] + sorted(choices)


def history(rows):
    if not isinstance(rows, list) or not rows:
        raise ValueError("expected a nonempty trace list")
    result = {}
    for row in rows:
        if not isinstance(row, dict) or row.keys() != {"id", "weight", "horizon_s", "outages"}:
            raise ValueError("check history fields")
        name = row["id"]
        if not isinstance(name, str) or not re.fullmatch("[A-Za-z0-9_-]{1,40}", name) or name in result:
            raise ValueError("invalid or duplicate trace ID")
        horizon = integer(row["horizon_s"], 1)
        integer(row["weight"], 1)
        if not isinstance(row["outages"], list):
            raise ValueError("expected outage list")
        spans = []
        for pair in row["outages"]:
            if not isinstance(pair, list) or len(pair) != 2:
                raise ValueError("expected [start_s, end_s]")
            start = integer(pair[0], 0, horizon - 1)
            spans.append([start, integer(pair[1], start + 1, horizon)])
        merged = []
        for start, end in sorted(spans):
            if merged and merged[-1][1] >= start:
                merged[-1][1] = max(merged[-1][1], end)
            else:
                merged.append([start, end])
        result[name] = {**row, "outages": merged}
    return result


def replay(job, trace, interval, explain=False):
    """Work in integer seconds. Only a fully written checkpoint survives an outage."""
    goal = job["compute_s"]
    write = job["write_s"]
    step = interval or goal
    now = saved = work = 0
    compute = writing = recovery = down = lost = 0
    completed = aborted = 0
    interrupted = False
    events = []
    horizon = trace["horizon_s"]
    for stop, up in trace["outages"] + [[horizon, horizon]]:
        # The initial launch is free. A start delayed by an outage at zero is free too.
        if interrupted:
            cost = job["restart_s"] + (job["restore_s"] if saved else 0)
            spent = min(stop - now, cost)
            recovery += spent
            now += spent
        available = stop - now
        # Jump over complete compute/write cycles. Never write after the final solve.
        cycles = min(available // (step + write), (goal - saved - 1) // step)
        completed += cycles
        compute += cycles * step
        writing += cycles * write
        saved += cycles * step
        now += cycles * (step + write)
        partial = min(step, goal - saved, stop - now)
        work = saved + partial
        now += partial
        compute += partial
        if work == goal:
            if explain:
                events.append(dict(at_s=now, event="finished", saved_s=saved))
            break
        phase = "compute"
        if partial == step:
            # A write may have no time to start. Only charge attempted writes.
            phase = "write"
            if now < stop:
                aborted += 1
                writing += stop - now
                now = stop
        elif not partial and not cycles and now > 0 and interrupted:
            phase = "recovery"
        if stop == horizon:
            if explain:
                events.append(dict(at_s=now, event="horizon", work_s=work, saved_s=saved))
            break
        if explain:
            events.append(dict(at_s=stop, event="outage", phase=phase, resume_s=up,
                               saved_s=saved, lost_s=partial, writes_completed=completed))
        lost += partial
        down += up - stop
        now = up
        if stop > 0:
            interrupted = True
    finish = now if work == goal else None
    volume = (completed + aborted) * job["checkpoint_mib"]
    violations = []
    if finish is None:
        violations.append("incomplete")
    deadline = job.get("deadline_s")
    if deadline is not None and (now > deadline or (now == deadline and finish is None)):
        violations.append("deadline")
    if "write_budget_mib" in job and volume > job["write_budget_mib"]:
        violations.append("writes")
    result = dict(finish_s=finish, compute_s=compute, lost_s=lost, write_s=writing,
                  recovery_s=recovery, down_s=down, checkpoints=completed,
                  partial_writes=aborted, charged_mib=volume, violations=violations)
    if explain:
        result["events"] = events
    return result


def score(job, traces, interval):
    runs = {name: replay(job, t, interval) for name, t in traces.items()}
    failures = {k: v["violations"] for k, v in runs.items() if v["violations"]}
    complete = all(r["finish_s"] is not None for r in runs.values())
    mean = worst = None
    if complete:
        total = sum(traces[k]["weight"] * v["finish_s"] for k, v in runs.items())
        mean = Fraction(total, sum(t["weight"] for t in traces.values()))
        worst = max(v["finish_s"] for v in runs.values())
    return dict(interval_s=interval, mean_s=mean, worst_s=worst, blocked=failures, runs=runs)


def choose(scores, objective):
    secondary = "worst_s" if objective == "mean_s" else "mean_s"
    options = [s for s in scores if not s["blocked"]]
    if not options:
        return None
    return min(options, key=lambda s: (s[objective], s[secondary], s["interval_s"]))["interval_s"]


def study(job, training, holdout=None, explain=None):
    choices = validate(job)
    traces = history(training)
    scores = {n: score(job, traces, n) for n in choices}
    winners = {k: choose(scores.values(), k) for k in ("mean_s", "worst_s")}
    result = dict(job=job, histories=traces, recommended_interval_s=winners,
                  policies=list(scores.values()))
    for s in scores.values():
        for name, run in s["runs"].items():
            base = scores[0]["runs"][name]["finish_s"]
            run["saved_vs_no_checkpoint_s"] = (None if base is None or run["finish_s"] is None
                                               else base - run["finish_s"])
    if explain is not None:
        name, interval = explain
        if name not in traces or interval not in scores:
            raise ValueError("select a training trace and a listed interval or zero")
        result["detail"] = dict(trace=name, interval_s=interval,
                                **replay(job, traces[name], interval, explain=True))
    if holdout is not None:
        unseen = history(holdout)
        if unseen.keys() & traces.keys():
            raise ValueError("holdout IDs must be separate")
        tests = {n: score(job, unseen, n) for n in choices}
        checks = {}
        for metric, picked in winners.items():
            best = choose(tests.values(), metric)
            applied = tests.get(picked)
            regret = None
            if applied and not applied["blocked"] and best is not None:
                regret = applied[metric] - tests[best][metric]
            checks[metric] = dict(selected=applied, hindsight_interval_s=best, regret_s=regret)
        result["validation"] = dict(histories=unseen, checks=checks)
    return result


def summary(result):
    def seconds(value):
        return "unknown" if value is None else f"{float(value):.1f}"

    def label(interval):
        if interval is None:
            return "none feasible"
        return "off" if interval == 0 else f"{interval}s"

    lines = ["Interval    Mean(s)   Worst(s)   Blocked traces"]
    for s in result["policies"]:
        reasons = ", ".join(k + " (" + "/".join(v) + ")" for k, v in s["blocked"].items())
        lines.append(f'{label(s["interval_s"]):<10} {seconds(s["mean_s"]):>8} '
                     f'{seconds(s["worst_s"]):>10}   {reasons or "-"}')
    for metric, n in result["recommended_interval_s"].items():
        criterion = "mean" if metric == "mean_s" else "worst case"
        line = f"Lowest {criterion} = {label(n)}"
        if "validation" in result:
            check = result["validation"]["checks"][metric]
            chosen = check["selected"]
            if chosen and chosen["blocked"]:
                line += " | blocked on holdout"
            elif chosen:
                line += (f' | holdout {seconds(chosen[metric])}s'
                         f' | regret {seconds(check["regret_s"])}s')
        lines.append(line)
    return "\n".join(lines)


def unique(pairs):
    if len(dict(pairs)) != len(pairs):
        raise ValueError("duplicate JSON field")
    return dict(pairs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("history", type=Path)
    parser.add_argument("--holdout", type=Path)
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--explain", nargs=2, metavar=("TRACE", "INTERVAL"))
    output.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    try:
        data = {k: v.read_bytes() for k, v in vars(args).items() if isinstance(v, Path)}
        parsed = {k: json.loads(v, object_pairs_hook=unique) for k, v in data.items()}
        explain = None if not args.explain else (args.explain[0], int(args.explain[1]))
        if "holdout" in parsed and parsed["holdout"] is None:
            raise ValueError("expected holdout trace list")
        result = study(parsed["job"], parsed["history"], parsed.get("holdout"), explain)
        result["sha256"] = {k: sha256(v).hexdigest() for k, v in data.items()}
        if args.summary:
            print(summary(result))
        else:
            print(json.dumps(result, indent=2, default=float))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
