from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest


class TeacherStudentDisagreementTests(unittest.TestCase):
    def _write_run(
        self,
        root: Path,
        *,
        name: str,
        score: float,
        runtime_log: list[dict[str, object]] | None = None,
        edit_rows: list[dict[str, object]] | None = None,
        commit_rows: list[dict[str, object]] | None = None,
    ) -> Path:
        run_dir = root / name
        run_dir.mkdir(parents=True)
        (run_dir / "summary.json").write_text(
            json.dumps(
                {
                    "benchmark_native_evaluation": {
                        "summary": {"available_average_normalized_10": score}
                    }
                }
            ),
            encoding="utf-8",
        )
        (run_dir / "graph.json").write_text(
            json.dumps(
                {
                    "topic": name,
                    "metadata": {
                        "runtime_controller_log": runtime_log or [],
                        "parallel_edit_rows": edit_rows or [],
                        "post_round_commit_rows": commit_rows or [],
                    },
                }
            ),
            encoding="utf-8",
        )
        return run_dir

    def test_analysis_reports_disagreement_subsets_and_paired_outcomes(self) -> None:
        from idea_graph.teacher_student_disagreement import (
            analyze_teacher_student_disagreement,
        )

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            teacher_a = self._write_run(root, name="teacher-a", score=6.0)
            learned_a = self._write_run(
                root,
                name="learned-a",
                score=8.0,
                runtime_log=[
                    {
                        "round": "Round1",
                        "role": "MechanismProposer",
                        "selected_candidate_id": "c2",
                        "signal_teacher_candidate_id": "c1",
                    },
                    {
                        "round": "Round1",
                        "role": "EvaluationDesigner",
                        "selected_candidate_id": "c3",
                        "signal_teacher_candidate_id": "c3",
                    },
                ],
                edit_rows=[
                    {
                        "round_name": "Round1",
                        "selected_candidate_id": "misleading-replayed-row",
                    }
                ],
                commit_rows=[
                    {
                        "round_name": "Round2",
                        "commit_supervision": {"label": 1},
                        "signal_teacher_should_commit": False,
                    }
                ],
            )
            teacher_b = self._write_run(root, name="teacher-b", score=7.0)
            learned_b = self._write_run(
                root,
                name="learned-b",
                score=7.0,
                runtime_log=[
                    {
                        "round": "Round1",
                        "role": "MechanismProposer",
                        "selected_candidate_id": "c1",
                        "signal_teacher_candidate_id": "c1",
                    },
                    {
                        "round": "Round1",
                        "role": "EvaluationDesigner",
                        "selected_candidate_id": "c2",
                        "signal_teacher_candidate_id": "c2",
                    },
                ],
                commit_rows=[
                    {
                        "round_name": "Round2",
                        "commit_supervision": {"label": 0},
                        "signal_teacher_should_commit": False,
                    }
                ],
            )
            manifest = root / "run_manifest.jsonl"
            rows = [
                {
                    "group_id": "AIIB::a",
                    "benchmark": "AI_Idea_Bench_2025",
                    "baseline_name": "ours-eig-signal-heuristic",
                    "run_dir": str(teacher_a),
                },
                {
                    "group_id": "AIIB::a",
                    "benchmark": "AI_Idea_Bench_2025",
                    "baseline_name": "ours-eig-critic-graph-twohead",
                    "run_dir": str(learned_a),
                },
                {
                    "group_id": "live::b",
                    "benchmark": "liveideabench",
                    "baseline_name": "ours-eig-signal-heuristic",
                    "run_dir": str(teacher_b),
                },
                {
                    "group_id": "live::b",
                    "benchmark": "liveideabench",
                    "baseline_name": "ours-eig-critic-graph-twohead",
                    "run_dir": str(learned_b),
                },
            ]
            manifest.write_text(
                "".join(json.dumps(row) + "\n" for row in rows),
                encoding="utf-8",
            )

            result = analyze_teacher_student_disagreement(
                manifest,
                bootstrap_samples=100,
            )

            self.assertEqual(result["decision_summary"]["edit_decision_count"], 4)
            self.assertEqual(result["decision_summary"]["edit_agreement_rate"], 0.75)
            self.assertEqual(result["decision_summary"]["commit_agreement_rate"], 0.5)
            self.assertEqual(result["subsets"]["all"]["group_count"], 2)
            self.assertEqual(result["subsets"]["all"]["mean_delta"], 1.0)
            self.assertEqual(result["subsets"]["any_disagreement"]["mean_delta"], 2.0)
            self.assertEqual(result["subsets"]["no_disagreement"]["mean_delta"], 0.0)
            self.assertEqual(result["subsets"]["first_disagreement_edit"]["group_count"], 1)
            self.assertEqual(result["subsets"]["first_disagreement_commit"]["group_count"], 0)
            self.assertEqual(result["subsets"]["all"]["learned_wins"], 1)
            self.assertEqual(result["subsets"]["all"]["ties"], 1)

    def test_output_writer_emits_json_csv_and_markdown(self) -> None:
        from idea_graph.teacher_student_disagreement import (
            write_teacher_student_disagreement_outputs,
        )

        result = {
            "teacher_baseline": "teacher",
            "learned_baseline": "learned",
            "decision_summary": {
                "edit_decision_count": 2,
                "edit_agreement_rate": 0.5,
                "commit_decision_count": 1,
                "commit_agreement_rate": 1.0,
            },
            "subsets": {
                "all": {
                    "group_count": 1,
                    "teacher_mean": 6.0,
                    "learned_mean": 7.0,
                    "mean_delta": 1.0,
                    "bootstrap_ci": [1.0, 1.0],
                    "learned_wins": 1,
                    "ties": 0,
                    "teacher_wins": 0,
                }
            },
            "group_rows": [
                {
                    "group_id": "g1",
                    "benchmark": "AI_Idea_Bench_2025",
                    "teacher_score": 6.0,
                    "learned_score": 7.0,
                    "delta": 1.0,
                    "edit_agreement_rate": 0.5,
                    "commit_agreement_rate": 1.0,
                    "first_disagreement_type": "edit",
                    "first_disagreement_round": 1,
                }
            ],
        }

        with TemporaryDirectory() as tmp:
            paths = write_teacher_student_disagreement_outputs(result, Path(tmp))
            self.assertTrue(paths["json"].exists())
            self.assertTrue(paths["csv"].exists())
            self.assertTrue(paths["markdown"].exists())
            markdown = paths["markdown"].read_text(encoding="utf-8")
            self.assertIn("Teacher--Student Disagreement Analysis", markdown)
            self.assertIn("| All groups | 1 | 6.000 | 7.000 | +1.000", markdown)


if __name__ == "__main__":
    unittest.main()
