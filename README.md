# CFD checkpoint planner

How often should an airflow simulation save its state? In the synthetic study, saving every **400 seconds** of useful computation gives the lowest weighted mean finish time. Saving every **150 seconds** cuts the worst finish by 10 seconds, at a cost of about 85 seconds on average.

![At a 400 second interval the training mean is 1132 seconds and the worst result is 1470. At 150 seconds the mean is 1216 and the worst is 1460.](intervals.svg)

## Reproduce the decision

Use Python 3.10+ with the standard library. The model runs offline and launches no solver or cluster jobs.

```sh
python planner.py job.json history.json --summary
python planner.py job.json history.json --holdout unseen.json --summary
python planner.py job.json history.json --explain repeated 200
python -m unittest -v
```

The job needs 1,000 seconds of useful work. Writing a snapshot takes 20 seconds. The 100-second interval would write too much data. With checkpointing off, two traces miss the deadline.

The second command tests the original choices against a separate trace. The 400-second policy finishes in **1,665 seconds**, while the 150-second policy finishes in **1,485 seconds**. In hindsight, 200 seconds was optimal for that trace. The extra time relative to the best feasible choice is reported as regret. Holdout data never selects the training winners.

The third command shows why a write can be expensive. Look at `detail.events`. At 220 seconds a write has just finished, so the checkpoint survives. At 280 seconds recovery is interrupted. At 760 seconds a partially written checkpoint fails and 200 seconds of work must be repeated.

## Model and data

All included histories and costs are invented. For private studies, keep permitted inputs and reports in `local-data/` along with acquisition and licensing notes. Omit `--summary` to retain the JSON policy comparisons, normalized histories and SHA-256 digests. Positive `saved_vs_no_checkpoint_s` means the policy finished sooner on that same trace.

- **Job** — use integer seconds and MiB. Intervals measure useful work between saves. List 1–100 distinct positive intervals shorter than the solve. The planner adds interval 0 for no saves. It skips a final write when the solve finishes.
- **Traces** — each ID identifies one observed period with a positive integer weight, observation horizon and outage pairs in seconds from job submission. The model merges touching or overlapping outages. Each includes its start and excludes its end. A solve or write finishing exactly at the start survives. An outage at submission simply delays launch.
- **Recovery** — a restart costs `restart_s`, plus `restore_s` if there is a durable snapshot. A new interruption resets recovery. Writes block computation. Every started write consumes a full snapshot of the cumulative I/O allowance, including partial writes. This conservative charge differs from actual bytes transferred.
- **Selection** — optional `deadline_s` and `write_budget_mib` apply separately to every trace. Incomplete runs disqualify the policy. The planner never assumes uninterrupted time beyond the observed horizon. A null choice means no feasible policy. Equal scores use the other objective, then the smaller interval. The model assumes the same outage schedule for every candidate and does not model queue contention or changes in solver speed.

The tests compare the event calculation against a separate one-second simulator on 2,000 seeded cases.
