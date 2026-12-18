<h1 align="center">
  <img src="assets/idea-graph.svg" alt="idea-graph — Evolving Idea Graphs for multi-agent scientific ideation" width="100%">
</h1>

<p align="center">
  <a href="#quick-start">Quick start</a> &nbsp;·&nbsp;
  <a href="#paper-search">Paper search</a> &nbsp;·&nbsp;
  <a href="#how-it-works">How it works</a> &nbsp;·&nbsp;
  <a href="#run-outputs">Run outputs</a> &nbsp;·&nbsp;
  <a href="#benchmarks">Benchmarks</a> &nbsp;·&nbsp;
  <a href="scripts/README.md">Research guide</a>
</p>

**idea-graph** turns a research topic into a proposal you can inspect claim by claim. Five agents share an **Evolving Idea Graph (EIG)**. They propose a mechanism, flag risks, check prior work, design an experiment, and explain why the result would matter.

With paper search enabled, you can trace a novelty claim to a passage in a real abstract and see what experiment might distinguish the proposed method from prior work.

## Quick start

Run the [radar nowcasting example](examples/nowcasting.json) with **Python 3.10+**. This first run uses the standard library and deterministic templates. It needs no API key, GPU, or package installation.

```bash
git clone https://github.com/Jiangwen-Dong/idea-graph.git
cd idea-graph
python3 scripts/run_pipeline.py --input examples/nowcasting.json
```

Open `final_proposal.md` in the directory printed under `Artifacts`. For this example, expect **5 branches, 3 rounds, and 8 graph edits**. The template output helps you check the pipeline. Use a model for research proposals and paper comparisons.

To try your own topic, edit a copy of the example. Supply a `topic` and a `literature` list of short notes or excerpts. The filename supplies the name if you omit `name`.

## Paper search

### Retrieve papers without a model

The [graph calibration example](examples/graph-calibration.json) contains only a topic. Adding `--paper-search` sends a search query to OpenAlex and, if needed, Crossref. You can omit the `literature` list in this mode.

```bash
python3 scripts/run_pipeline.py --input examples/graph-calibration.json --paper-search
```

Open `paper_search.json` to inspect the queries, titles, source links, and abstracts. The deterministic backend retrieves papers and leaves the comparisons to you.

### Ask the agents to compare prior work

Choose a model endpoint and set the named environment variable in your shell. Keep the key itself out of the JSON file.

| Endpoint | Configuration | Key variable |
| --- | --- | --- |
| Local vLLM serving `qwen3-8b` on port 8000 | [vllm.example.json](configs/vllm.example.json) | `IDEA_GRAPH_API_KEY` |
| DashScope hosted Qwen | [openai_compatible.example.json](configs/openai_compatible.example.json) | `DASHSCOPE_API_KEY` |

Set `config` to the matching file. For a different OpenAI-compatible endpoint, edit `base_url`, `model`, and `api_key_env` in a local copy. The connectivity check and the pipeline send prompts to the configured endpoint and may incur provider charges.

```bash
config=configs/vllm.example.json
python3 scripts/check_openai_compatible.py --llm-config "$config"
python3 scripts/run_pipeline.py --input examples/graph-calibration.json \
  --agent-backend openai-compatible --llm-config "$config" --paper-search
```

Look for **Prior work checked** in `final_proposal.md`. In one Qwen3-8B run, `[P1]` referred to [Bahi’s preprint on graph neural network calibration](https://arxiv.org/abs/2607.10804). Here is a summary of the agent’s comparison.

| Question | What the run suggested |
| --- | --- |
| What overlaps? | Both methods aim to keep a graph model’s confidence aligned with its accuracy when the data distribution changes. |
| What might differ? | The preprint derives a temperature scaling strategy. The proposal trains with adversarial perturbations. |
| How could we check? | Keep the graph, model architecture, and distribution shift fixed. Compare calibration error after temperature scaling and after adversarial training. |

Paper IDs belong to one run. Search results and model judgments can vary. **An abstract comparison cannot establish novelty.** Read the source before relying on a claim.

<details>
<summary><strong>How the paper tools work and what leaves your machine</strong></summary>

1. The seed agents suggest keyword queries. `search_papers` runs at most two distinct queries, prioritizing the novelty and mechanism agents. It can use the topic if needed. Each query returns up to four papers with abstracts from [OpenAlex](https://openalex.org/), with [Crossref](https://www.crossref.org/) as a fallback. The optional `OPENALEX_API_KEY` variable supplies an OpenAlex key.
2. The novelty agent can use `read_paper` on up to three results. It selects numbered passages. The pipeline copies the text from the retrieved abstracts and shares the evidence with all roles before the first round.
3. After synthesis the agent checks the final method against each reviewed abstract, with one additional model call per paper before retries. It records overlap, a possible difference, and a suggested test.

Search is off by default. Enabling it sends queries to external indexes. A configured model endpoint receives prompts, including relevant input and evidence. If retrieval fails, the run can still finish. Check `status` and `errors` in `paper_search.json` before interpreting the proposal.

</details>

## How it works

The [graph schema](src/idea_graph/schema.py) distinguishes a problem, hypothesis, method, risk, and evaluation plan. Edges record which claims support, contradict, or depend on one another.

1. **Seed.** Each role starts a branch. When enabled, paper search supplies evidence before round one.
2. **Edit.** In the default `ours-eig` run, active agents read the same snapshot. The runtime merges their proposed edits and checks whether the graph is ready to commit.
3. **Synthesize.** Once the graph is ready or the run reaches its round limit (three by default), the writer turns a [selected chain of claims](src/idea_graph/claim_chain.py) into a proposal.

The figure shows the optional [two-head graph critic](scripts/README.md#learned-controllers), which can score both edits and the decision to commit. The default run uses graph-based rules and needs no checkpoint.

![Agents edit a shared graph of claims. The optional graph critic scores edits and decides when to synthesize a proposal.](assets/fig-framework.png)

## Run outputs

Each run gets a directory under `outputs/`. Use `--output-dir` to choose a different parent.

| Open this file | To find |
| --- | --- |
| `final_proposal.md` | The hypothesis, method, experiment plan, limitations, and any prior work checked |
| `paper_search.json` | Search calls, source links, abstracts, and comparisons when search is enabled |
| `summary.json` | Round count, stopping reason, action sources, and scores |
| `graph.json` | Nodes, edges, agent actions, and the subgraph used for the proposal |
| `evaluation.md` and `evaluation.json` | Local diagnostics, including a word-overlap measure of novelty |

When search is enabled, the novelty diagnostic compares wording against the titles and passages the agents read. If there is no retrieved evidence or other reference metadata, the score is unavailable.

## Benchmarks

Try one item from [AI Idea Bench 2025](https://huggingface.co/datasets/yanshengqiu/AI_Idea_Bench_2025) or [LiveIdeaBench](https://huggingface.co/datasets/6cf/liveideabench). These commands fetch missing metadata into `data/benchmarks/` and exercise the loaders with deterministic agents.

```bash
python3 scripts/run_pipeline.py --benchmark ai_idea_bench_2025 --benchmark-index 13 --download-if-missing
python3 scripts/run_pipeline.py --benchmark liveideabench --benchmark-index 47 --download-if-missing
```

Closed benchmark runs exclude paper search. For exploration, `--io-mode assistant --paper-search` enables retrieval on a benchmark topic. Keep those runs separate from closed comparisons.

See the [research guide](scripts/README.md) for model-backed evaluation, scoring limits, baseline comparisons, and controller training.

## Development

Install the full research dependencies for PDF processing, learned controllers, and tests. These commands assume a Bash shell at the repository root.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[test]"
python -m pytest -q
```

Keep local settings in `configs/*.local.json`. The [ignore rules](.gitignore) also cover the default output and data directories. Review traces before sharing them because they can contain prompts and input text.

[Source](src/idea_graph/) · [Examples](examples/) · [Tests](tests/) · [MIT license](LICENSE)
