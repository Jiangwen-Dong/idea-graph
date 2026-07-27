from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from idea_graph.teacher_student_disagreement import (
    DEFAULT_LEARNED_BASELINE,
    DEFAULT_TEACHER_BASELINE,
    analyze_teacher_student_disagreement,
    write_teacher_student_disagreement_outputs,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Analyze same-state teacher--student disagreement and paired downstream scores."
    )
    parser.add_argument("--run-manifest", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--teacher-baseline", default=DEFAULT_TEACHER_BASELINE)
    parser.add_argument("--learned-baseline", default=DEFAULT_LEARNED_BASELINE)
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    result = analyze_teacher_student_disagreement(
        args.run_manifest,
        teacher_baseline=args.teacher_baseline,
        learned_baseline=args.learned_baseline,
        bootstrap_samples=max(1, args.bootstrap_samples),
    )
    paths = write_teacher_student_disagreement_outputs(result, args.output_root)
    print(f"Analyzed {result['pair_count']} paired runs.")
    for path in paths.values():
        print(path)


if __name__ == "__main__":
    main()
