import json
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import run_pipeline
from scripts.run_pipeline import build_parser


def test_quick_start_runs_without_site_packages(tmp_path: Path) -> None:
    result = subprocess.run(
        [
            sys.executable, "-I", "-S", "scripts/run_pipeline.py",
            "--input", "examples/nowcasting.json", "--output-dir", str(tmp_path),
        ],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    run_dir = Path(result.stdout.strip().splitlines()[-1])
    assert run_dir.parent == tmp_path
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["instance_metadata"]["agent_backend"] == "deterministic"
    assert summary["instance_metadata"]["runtime_protocol"] == "parallel_graph_v2"
    assert summary["executed_round_count"] > 0
    assert summary["action_source_counts"]["parallel_deterministic"] == summary["action_count"] > 0
    assert (run_dir / "final_proposal.md").is_file()
    assert not (run_dir / "paper_search.json").exists()


def test_run_pipeline_parser_accepts_runtime_protocol() -> None:
    parser = build_parser()

    args = parser.parse_args(["--runtime-protocol", "parallel_graph_v2"])

    assert args.runtime_protocol == "parallel_graph_v2"


def test_cli_requires_a_single_input_source() -> None:
    with pytest.raises(SystemExit) as caught:
        build_parser().parse_args(["--input", "example.json", "--benchmark", "liveideabench"])
    assert caught.value.code == 2


def test_cli_explains_topic_only_input(monkeypatch: pytest.MonkeyPatch) -> None:
    path = ROOT / "examples" / "graph-calibration.json"
    monkeypatch.setattr(sys, "argv", ["run_pipeline.py", "--input", str(path)])
    with pytest.raises(SystemExit, match="--paper-search"):
        run_pipeline.main()


def test_invalid_literature_cannot_become_evidence(tmp_path: Path) -> None:
    path = tmp_path / "bad.json"
    path.write_text('{"topic":"Graph calibration","literature":[null]}', encoding="utf-8")
    with pytest.raises(ValueError, match="list of strings"):
        run_pipeline.load_instance(path, allow_empty_literature=True)


def test_run_pipeline_parser_does_not_default_to_tracked_sample_file() -> None:
    parser = build_parser()

    args = parser.parse_args([])

    assert args.input is None


def test_run_pipeline_requires_input_when_no_benchmark(monkeypatch: pytest.MonkeyPatch) -> None:
    parser = build_parser()
    args = parser.parse_args([])

    monkeypatch.setattr(run_pipeline.argparse.ArgumentParser, "parse_args", lambda self: args)

    with pytest.raises(SystemExit, match="Use --input <instance.json> or select --benchmark"):
        run_pipeline.main()


def test_paper_search_does_not_change_closed_benchmark_or_baseline_defaults(monkeypatch):
    args = build_parser().parse_args([])
    assert args.paper_search is False
    assert args.runtime_protocol is None
    monkeypatch.setattr(sys, "argv", ["run_pipeline.py", "--benchmark", "liveideabench", "--paper-search"])
    with pytest.raises(SystemExit, match="--io-mode assistant"):
        run_pipeline.main()


def test_topic_only_input_requires_search(tmp_path):
    path = tmp_path / "topic.json"
    path.write_text('{"topic":"Graph calibration"}', encoding="utf-8")
    with pytest.raises(ValueError, match="literature"):
        run_pipeline.load_instance(path)
    assert run_pipeline.load_instance(path, allow_empty_literature=True).literature == []
