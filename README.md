# Investigating Semantic Drift Through Repeated AI Paraphrasing

This project code tested 24 passages through 16 rounds of rewriting. Each passage used Qwen2.5 alone, SmolLM2 alone, or one of two alternating schedules. We measured each rewrite against the original for semantic similarity and length, and we reviewed selected claims, labeling each as preserved, missing, or contradicted.

- [`configs/main.yaml`](configs/main.yaml) and [`data/passages.jsonl`](data/passages.jsonl) define the prompt, model revisions, schedules, source passages, and claims.
- [`runs/main/`](runs/main/) contains the original run manifest, raw rewrites, scores, and completed human annotations.
- [`scripts/build_report.py`](scripts/build_report.py) rebuilds the three figures, results tables, and paired retention interval from the saved run.

## Rebuild the report

Use Python 3.10–3.12 and uv. Run this command from the project root.

```sh
uv run --locked python scripts/build_report.py
```

The figures and tables are written to `report/`. Pass `--output PATH` to use a different destination. Rebuilding from saved scores and labels requires no GPU or model downloads.

## Run the experiment again

```sh
uv run --locked --extra experiment python scripts/run_experiment.py --run-id replication --device cuda
uv run --locked --extra experiment python scripts/score_results.py runs/replication
```

The first run downloads the pinned models. To resume generation, repeat the same command with the same code and runtime.

The scorer creates a blinded `annotations.csv`. Label each claim `preserved`, `missing`, or `contradicted`, then build the report for the new run.

```sh
uv run --locked python scripts/build_report.py runs/replication --output report/replication
```
