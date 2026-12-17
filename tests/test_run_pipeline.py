import sys
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import run_pipeline
from scripts.run_pipeline import build_parser


def test_run_pipeline_parser_accepts_runtime_protocol() -> None:
    parser = build_parser()

    args = parser.parse_args(["--runtime-protocol", "parallel_graph_v2"])

    assert args.runtime_protocol == "parallel_graph_v2"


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
