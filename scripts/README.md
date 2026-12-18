# Research guide

[Quick start](../README.md#quick-start) · [Baselines](#compare-baselines) · [Scoring](#benchmark-scoring) · [Controllers](#learned-controllers) · [External integrations](#external-integrations)

Run commands from the repository root. The [quick start](../README.md#quick-start) needs only Python 3.10+. For the training and analysis tools, install the [research dependencies](../README.md#development).

## Compare baselines

Start with the same input and a separate output directory for each method. This example checks the local workflows with deterministic templates.

```bash
for method in direct self-refine graph-of-thought ours-eig; do
  python3 scripts/run_pipeline.py --input examples/nowcasting.json \
    --baseline "$method" --output-dir "outputs/compare/$method"
done
```

| `--baseline` | How it generates a proposal |
| --- | --- |
| `direct` | Drafts one proposal |
| `self-refine` | Drafts, critiques, and revises |
| `graph-of-thought` | Generates and scores candidates over three rounds before synthesis |
| `ours-eig` | Merges role-specific edits into a shared graph and checks maturity after each round |

For a model comparison, add the same `--agent-backend openai-compatible --llm-config "$config"` to each command. Set up the [model endpoint](../README.md#ask-the-agents-to-compare-prior-work) first. After each run, check the console diagnostics and `action_source_counts` in `summary.json` for fallbacks.

The [pipeline](run_pipeline.py) defaults to `parallel_graph_v2` for EIG. Compare against `--runtime-protocol sequential_graph_v2` for ordered updates or `sequential_v1` for the legacy runtime. Use `--max-rounds 3 --disable-maturity-stop` to fix the round budget. See the [baseline definitions](../src/idea_graph/baselines.py) for accepted variants.

## Benchmark scoring

The [AI Idea Bench 2025 loader](../src/idea_graph/benchmarks/ai_idea_bench_2025.py) looks up a benchmark ID first and falls back to a zero-based position. [LiveIdeaBench](../src/idea_graph/benchmarks/liveideabench.py) uses zero-based rows and supports `--benchmark-keyword`. Record the resolved index printed by the CLI.

### Single run

This example uses a running local Qwen endpoint for both generation and judging. The judge makes additional model calls.

```bash
config=configs/vllm.example.json
python3 scripts/run_pipeline.py --benchmark liveideabench --benchmark-index 47 \
  --download-if-missing --agent-backend openai-compatible \
  --llm-config "$config" --native-eval
```

Local `evaluation.json` scores are diagnostics. For benchmark results, inspect each metric’s `available` field in `benchmark_native_evaluation.json` and read the notes in `benchmark_native_evaluation.md`.

- **AI Idea Bench 2025.** Single-run scoring leaves novelty assessment (NA), feasibility assessment (FA), and Ideas Competition (IC) unavailable. They require additional paper collections, retrieval, or matched runs across systems.
- **LiveIdeaBench.** The [scorer](../src/idea_graph/benchmark_scoring.py) applies the public rubric with one configured judge. Scores can differ from the original judge ensemble.

### Re-score a saved proposal

[Evaluate a run](analysis/evaluate_run.py) reads `graph.json` and rewrites the local evaluation files and score fields in `summary.json`. The following command selects the latest nowcasting run in the default output directory.

```bash
run_dir=$(find outputs -mindepth 1 -maxdepth 1 -type d -name '*-radar-nowcasting*' | sort | tail -n 1)
test -n "$run_dir" && python3 scripts/analysis/evaluate_run.py --run-dir "$run_dir"
```

For a saved benchmark run, supply its directory and add `--native-eval --llm-config "$config"` to run the judge again.

### Batch comparison

Fetch both sets of metadata once, then select methods and items explicitly. This example runs two methods on one item from each benchmark.

```bash
python3 scripts/fetch_ai_idea_bench_2025.py
python3 scripts/fetch_liveideabench.py
python3 scripts/eval/run_quality_batch.py --llm-config configs/vllm.example.json \
  --baselines direct ours-eig --ai-indices 13 --live-row-indices 47
```

The [batch plan](../src/idea_graph/experiment_plans.py) gives `ours-eig` up to **five rounds**. The single-run CLI defaults to **three**. Match the budget when comparing them. [Batch reports](eval/run_quality_batch.py) go to `outputs/quality_batches/` by default.

The loaders cache data under `data/benchmarks/`. Use `--benchmark-root` on the single-run CLI for a different cache. Downloading the optional AI Idea Bench paper archive (about 31 GB) requires both `--include-paper-assets` and `--allow-large-download`.

## Learned controllers

The [framework diagram](../assets/fig-framework.png) shows the two-head variant. One head scores candidate edits and the other estimates when to commit. Trained checkpoints and training traces are separate research artifacts. The repository includes the code to produce them.

| Stage | Entry points |
| --- | --- |
| Collect offline traces | [Collect training episodes](data_prep/collect_critic_train_episodes.py) |
| Prepare supervision | [Build graph data](data_prep/build_graph_critic_dataset.py) · [Build two-head data](data_prep/build_parallel_two_head_dataset.py) |
| Train a critic | [Text](train/train_text_critic.py) · [Relation graph](train/train_relation_graph_critic.py) · [Two-head graph](train/train_relation_graph_two_head_critic.py) |
| Evaluate controller decisions | [Calibrate thresholds](train/calibrate_joint_controller.py) · [Run an evaluation packet](eval/run_controller_eval_packet.py) · [Summarize behavior](analysis/export_controller_behavior_summary.py) |

Use `--help` on each script for its input directories and flags. The learned baselines `ours-eig-critic-text`, `ours-eig-critic-graph`, and `ours-eig-critic-graph-twohead` require the corresponding model. For a comparison without trained weights, see `ours-eig-signal-heuristic`, `ours-eig-random-control`, or `ours-eig-fixed-control` with the [fixed schedule](../configs/fixed_control_policy.example.json).

## External integrations

Start with the [adapter configuration](../configs/external_baselines.example.json) or the [paper-specific settings](../configs/external_baselines.paper_faithful.example.json). Copy the file to `configs/external_baselines.local.json`, enable the methods you need, and set local paths and environment-variable names. Native integrations require their upstream repositories and dependencies.

```bash
python3 scripts/eval/check_external_baselines.py \
  --external-baseline-config configs/external_baselines.local.json
```

Pass that same flag to `run_pipeline.py` with `--baseline ai-researcher`, `scipip`, or `virsci`. The [local variants](../src/idea_graph/baselines.py) have separate names, `ai-researcher-guided`, `scipip-structured`, and `virsci-discussion`. Record the adapter and execution mode when reporting results.
