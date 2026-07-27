from __future__ import annotations

import csv
import json
import math
import random
import statistics
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

DEFAULT_TEACHER_BASELINE = "ours-eig-signal-heuristic"
DEFAULT_LEARNED_BASELINE = "ours-eig-critic-graph-twohead"


def _round_index(value: object) -> int:
    text = str(value or "").strip()
    if text.lower().startswith("round"):
        text = text[5:]
    try:
        return int(text)
    except (TypeError, ValueError):
        return 0


def _load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object in {path}.")
    return dict(payload)


def _load_manifest(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_number, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        payload = json.loads(stripped)
        if not isinstance(payload, dict):
            raise ValueError(f"{path} line {line_number} must contain a JSON object.")
        rows.append(dict(payload))
    return rows


def _resolve_run_dir(raw_path: object, *, manifest_path: Path) -> Path:
    run_dir = Path(str(raw_path or "").strip())
    if not str(run_dir):
        raise ValueError("Manifest row is missing run_dir.")
    if run_dir.is_absolute() and run_dir.exists():
        return run_dir
    candidates = [Path.cwd() / run_dir, manifest_path.parent / run_dir]
    candidates.extend(parent / run_dir for parent in manifest_path.parents)
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    raise FileNotFoundError(f"Could not resolve run directory {run_dir!s} from {manifest_path}.")


def _baseline_name(row: Mapping[str, Any]) -> str:
    return str(row.get("paper_baseline_name") or row.get("baseline_name") or "").strip()


def _pair_key(row: Mapping[str, Any]) -> str:
    group_id = str(row.get("group_id") or row.get("instance_name") or "").strip()
    seed = row.get("run_seed")
    return f"{group_id}::seed={seed}" if seed is not None else group_id


def _native_score(summary: Mapping[str, Any]) -> float:
    native = summary.get("benchmark_native_evaluation", {})
    if not isinstance(native, Mapping):
        raise ValueError("Run summary is missing benchmark_native_evaluation.")
    native_summary = native.get("summary", {})
    if not isinstance(native_summary, Mapping):
        raise ValueError("Run summary is missing benchmark-native summary values.")
    value = native_summary.get("available_average_normalized_10")
    if value is None:
        raise ValueError("Run summary is missing available_average_normalized_10.")
    return float(value)


def heuristic_edit_candidate_id(row: Mapping[str, Any]) -> str:
    candidate_id = str(row.get("signal_teacher_candidate_id") or "").strip()
    if not candidate_id:
        raise ValueError("Runtime controller log is missing signal_teacher_candidate_id.")
    return candidate_id


def heuristic_commit_recommendation(row: Mapping[str, Any]) -> bool:
    if row.get("signal_teacher_should_commit") is None:
        raise ValueError("Commit row is missing signal_teacher_should_commit.")
    return bool(row["signal_teacher_should_commit"])


def _learned_commit_decision(row: Mapping[str, Any]) -> bool:
    supervision = row.get("commit_supervision", {})
    if isinstance(supervision, Mapping) and supervision.get("label") is not None:
        return bool(int(supervision["label"]))
    if row.get("should_commit") is not None:
        return bool(row["should_commit"])
    raise ValueError("Commit row is missing a learned commit decision.")


def _mean(values: Sequence[float]) -> float:
    return round(float(statistics.mean(values)), 4) if values else 0.0


def _bootstrap_ci(values: Sequence[float], *, samples: int, seed: int = 0) -> list[float]:
    if not values:
        return [0.0, 0.0]
    if len(values) == 1:
        value = round(float(values[0]), 4)
        return [value, value]
    generator = random.Random(seed)
    means: list[float] = []
    values_list = list(values)
    for _ in range(max(1, samples)):
        sample = [values_list[generator.randrange(len(values_list))] for _ in values_list]
        means.append(float(statistics.mean(sample)))
    means.sort()
    lower = means[max(0, math.floor(0.025 * (len(means) - 1)))]
    upper = means[min(len(means) - 1, math.floor(0.975 * (len(means) - 1)))]
    return [round(lower, 4), round(upper, 4)]


def _subset_summary(rows: Sequence[Mapping[str, Any]], *, bootstrap_samples: int) -> dict[str, Any]:
    teacher_scores = [float(row["teacher_score"]) for row in rows]
    learned_scores = [float(row["learned_score"]) for row in rows]
    deltas = [float(row["delta"]) for row in rows]
    return {
        "group_count": len(rows),
        "teacher_mean": _mean(teacher_scores),
        "learned_mean": _mean(learned_scores),
        "mean_delta": _mean(deltas),
        "bootstrap_ci": _bootstrap_ci(deltas, samples=bootstrap_samples),
        "learned_wins": sum(delta > 0.0 for delta in deltas),
        "ties": sum(delta == 0.0 for delta in deltas),
        "teacher_wins": sum(delta < 0.0 for delta in deltas),
    }


def _load_run(row: Mapping[str, Any], *, manifest_path: Path) -> dict[str, Any]:
    run_dir = _resolve_run_dir(row.get("run_dir"), manifest_path=manifest_path)
    summary = _load_json(run_dir / "summary.json")
    graph = _load_json(run_dir / "graph.json")
    metadata = graph.get("metadata", {})
    if not isinstance(metadata, Mapping):
        metadata = {}
    return {
        "manifest": dict(row),
        "score": _native_score(summary),
        "metadata": dict(metadata),
    }


def analyze_teacher_student_disagreement(
    run_manifest_path: str | Path,
    *,
    teacher_baseline: str = DEFAULT_TEACHER_BASELINE,
    learned_baseline: str = DEFAULT_LEARNED_BASELINE,
    teacher_edit_decider: Callable[[Mapping[str, Any]], str] = heuristic_edit_candidate_id,
    teacher_commit_decider: Callable[[Mapping[str, Any]], bool] = heuristic_commit_recommendation,
    bootstrap_samples: int = 2000,
) -> dict[str, Any]:
    manifest_path = Path(run_manifest_path).resolve()
    paired: dict[str, dict[str, dict[str, Any]]] = {}
    for row in _load_manifest(manifest_path):
        baseline = _baseline_name(row)
        if baseline not in {teacher_baseline, learned_baseline}:
            continue
        paired.setdefault(_pair_key(row), {})[baseline] = _load_run(row, manifest_path=manifest_path)

    group_rows: list[dict[str, Any]] = []
    edit_total = 0
    edit_agreed = 0
    commit_total = 0
    commit_agreed = 0
    for pair_key, runs in sorted(paired.items()):
        if teacher_baseline not in runs or learned_baseline not in runs:
            continue
        teacher = runs[teacher_baseline]
        learned = runs[learned_baseline]
        learned_metadata = learned["metadata"]
        edit_rows = learned_metadata.get("runtime_controller_log", [])
        if not isinstance(edit_rows, list):
            edit_rows = []
        edit_events: list[tuple[int, bool]] = []
        for row in edit_rows:
            if not isinstance(row, Mapping):
                continue
            teacher_candidate_id = str(teacher_edit_decider(row)).strip()
            learned_candidate_id = str(row.get("selected_candidate_id") or "").strip()
            agreed = bool(teacher_candidate_id) and teacher_candidate_id == learned_candidate_id
            edit_events.append((_round_index(row.get("round") or row.get("round_name")), agreed))
            edit_total += 1
            edit_agreed += int(agreed)

        commit_rows = learned_metadata.get("post_round_commit_rows", [])
        if not isinstance(commit_rows, list):
            commit_rows = []
        commit_events: list[tuple[int, bool]] = []
        for row in commit_rows:
            if not isinstance(row, Mapping):
                continue
            learned_commit = _learned_commit_decision(row)
            teacher_commit = bool(teacher_commit_decider(row))
            agreed = learned_commit == teacher_commit
            commit_events.append((_round_index(row.get("round_name")), agreed))
            commit_total += 1
            commit_agreed += int(agreed)

        edit_disagreement_rounds = [round_index for round_index, agreed in edit_events if not agreed]
        commit_disagreement_rounds = [round_index for round_index, agreed in commit_events if not agreed]
        first_edit_round = min(edit_disagreement_rounds) if edit_disagreement_rounds else 0
        first_commit_round = min(commit_disagreement_rounds) if commit_disagreement_rounds else 0
        if first_edit_round and (not first_commit_round or first_edit_round <= first_commit_round):
            first_type = "edit"
            first_round = first_edit_round
        elif first_commit_round:
            first_type = "commit"
            first_round = first_commit_round
        else:
            first_type = "none"
            first_round = 0

        teacher_score = float(teacher["score"])
        learned_score = float(learned["score"])
        manifest = learned["manifest"]
        group_rows.append(
            {
                "pair_key": pair_key,
                "group_id": str(manifest.get("group_id") or pair_key),
                "benchmark": str(manifest.get("benchmark") or ""),
                "run_seed": manifest.get("run_seed"),
                "teacher_score": teacher_score,
                "learned_score": learned_score,
                "delta": round(learned_score - teacher_score, 4),
                "edit_decision_count": len(edit_events),
                "edit_agreement_rate": round(sum(agreed for _, agreed in edit_events) / len(edit_events), 4) if edit_events else 1.0,
                "commit_decision_count": len(commit_events),
                "commit_agreement_rate": round(sum(agreed for _, agreed in commit_events) / len(commit_events), 4) if commit_events else 1.0,
                "first_disagreement_type": first_type,
                "first_disagreement_round": first_round,
            }
        )

    subsets = {
        "all": group_rows,
        "no_disagreement": [row for row in group_rows if row["first_disagreement_type"] == "none"],
        "any_disagreement": [row for row in group_rows if row["first_disagreement_type"] != "none"],
        "first_disagreement_edit": [row for row in group_rows if row["first_disagreement_type"] == "edit"],
        "first_disagreement_commit": [row for row in group_rows if row["first_disagreement_type"] == "commit"],
    }
    benchmark_subsets: dict[str, dict[str, Any]] = {}
    for benchmark in sorted({str(row["benchmark"]) for row in group_rows}):
        benchmark_rows = [row for row in group_rows if row["benchmark"] == benchmark]
        benchmark_subsets[benchmark] = {
            "all": _subset_summary(benchmark_rows, bootstrap_samples=bootstrap_samples),
            "any_disagreement": _subset_summary(
                [row for row in benchmark_rows if row["first_disagreement_type"] != "none"],
                bootstrap_samples=bootstrap_samples,
            ),
        }
    return {
        "teacher_baseline": teacher_baseline,
        "learned_baseline": learned_baseline,
        "pair_count": len(group_rows),
        "decision_summary": {
            "edit_decision_count": edit_total,
            "edit_agreement_rate": round(edit_agreed / edit_total, 4) if edit_total else 1.0,
            "commit_decision_count": commit_total,
            "commit_agreement_rate": round(commit_agreed / commit_total, 4) if commit_total else 1.0,
        },
        "subsets": {
            name: _subset_summary(rows, bootstrap_samples=bootstrap_samples)
            for name, rows in subsets.items()
        },
        "benchmark_subsets": benchmark_subsets,
        "group_rows": group_rows,
    }


def _format_delta(value: object) -> str:
    return f"{float(value):+.3f}"


def render_teacher_student_disagreement_markdown(result: Mapping[str, Any]) -> str:
    decision = result.get("decision_summary", {})
    if not isinstance(decision, Mapping):
        decision = {}
    lines = [
        "# Teacher--Student Disagreement Analysis",
        "",
        f"- teacher: `{result.get('teacher_baseline', '')}`",
        f"- learned: `{result.get('learned_baseline', '')}`",
        f"- paired groups: `{result.get('pair_count', len(result.get('group_rows', [])))}`",
        f"- edit agreement: `{float(decision.get('edit_agreement_rate', 0.0)):.4f}` over `{decision.get('edit_decision_count', 0)}` decisions",
        f"- commit agreement: `{float(decision.get('commit_agreement_rate', 0.0)):.4f}` over `{decision.get('commit_decision_count', 0)}` decisions",
        "",
        "| Subset | N | Teacher Avg. | Learned Avg. | Delta | 95% CI | Learned W/T/L |",
        "|---|---:|---:|---:|---:|---|---:|",
    ]
    labels = {
        "all": "All groups",
        "no_disagreement": "No controller disagreement",
        "any_disagreement": "Any disagreement",
        "first_disagreement_edit": "First disagreement: edit",
        "first_disagreement_commit": "First disagreement: commit",
    }
    subsets = result.get("subsets", {})
    if isinstance(subsets, Mapping):
        for key in labels:
            payload = subsets.get(key, {})
            if not isinstance(payload, Mapping):
                continue
            ci = payload.get("bootstrap_ci", [0.0, 0.0])
            ci_text = f"[{float(ci[0]):+.3f}, {float(ci[1]):+.3f}]" if isinstance(ci, Sequence) and len(ci) >= 2 else ""
            lines.append(
                f"| {labels[key]} | {int(payload.get('group_count', 0))} | "
                f"{float(payload.get('teacher_mean', 0.0)):.3f} | "
                f"{float(payload.get('learned_mean', 0.0)):.3f} | "
                f"{_format_delta(payload.get('mean_delta', 0.0))} | {ci_text} | "
                f"{int(payload.get('learned_wins', 0))}/{int(payload.get('ties', 0))}/{int(payload.get('teacher_wins', 0))} |"
            )
    return "\n".join(lines) + "\n"


def write_teacher_student_disagreement_outputs(
    result: Mapping[str, Any],
    output_root: str | Path,
) -> dict[str, Path]:
    output_dir = Path(output_root)
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "teacher_student_disagreement.json"
    csv_path = output_dir / "teacher_student_disagreement_groups.csv"
    markdown_path = output_dir / "teacher_student_disagreement.md"
    json_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    group_rows = result.get("group_rows", [])
    normalized_rows = [dict(row) for row in group_rows if isinstance(row, Mapping)] if isinstance(group_rows, list) else []
    fieldnames = [
        "pair_key",
        "group_id",
        "benchmark",
        "run_seed",
        "teacher_score",
        "learned_score",
        "delta",
        "edit_decision_count",
        "edit_agreement_rate",
        "commit_decision_count",
        "commit_agreement_rate",
        "first_disagreement_type",
        "first_disagreement_round",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(normalized_rows)
    markdown_path.write_text(render_teacher_student_disagreement_markdown(result), encoding="utf-8")
    return {"json": json_path, "csv": csv_path, "markdown": markdown_path}


__all__ = [
    "DEFAULT_LEARNED_BASELINE",
    "DEFAULT_TEACHER_BASELINE",
    "analyze_teacher_student_disagreement",
    "heuristic_edit_candidate_id",
    "heuristic_commit_recommendation",
    "render_teacher_student_disagreement_markdown",
    "write_teacher_student_disagreement_outputs",
]
