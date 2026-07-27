from __future__ import annotations

import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from idea_graph import external_baselines
from idea_graph.baselines import BASELINE_SPECS, _resolve_selected_seed_indices
from idea_graph.experiment_plans import MAIN_METHOD_PLANS
from idea_graph.models import FinalProposal, IdeaGraph


def _proposal(title: str = "Budget-scaled proposal") -> FinalProposal:
    return FinalProposal(
        title=title,
        problem="A concrete scientific problem.",
        existing_methods="Current methods leave a measurable gap.",
        motivation="The gap motivates a targeted study.",
        hypothesis="The proposed mechanism should improve the target outcome.",
        method="Test the mechanism with controlled experiments.",
        evaluation="Compare against strong baselines with ablations.",
        significance="The result would clarify the mechanism.",
        caveats="The study may require careful calibration.",
    )


def _graph() -> IdeaGraph:
    return IdeaGraph(
        topic="Reliable scientific proposal generation",
        literature=[],
        metadata={
            "instance_name": "budget-test",
            "benchmark_input_packet": {
                "topic": "Reliable scientific proposal generation",
                "task_instruction": "Propose one testable research idea.",
                "reference_packet": [],
            },
        },
    )


def _backend() -> SimpleNamespace:
    settings = SimpleNamespace(
        model="qwen3-8b",
        sanitized_dict=lambda: {"model": "qwen3-8b"},
    )
    return SimpleNamespace(settings=settings)


def test_budget_aliases_inherit_source_config_and_apply_native_defaults() -> None:
    config = {
        "ai-researcher": {"execution_mode": "openai-compatible", "ideas_n": 4},
        "scipip": {"execution_mode": "openai-compatible"},
        "virsci": {"execution_mode": "benchmark-fixed-topic", "discussion_turns": 3},
    }

    ai_source, ai_entry = external_baselines.resolve_external_baseline_request(
        "ai-researcher-budget", config
    )
    scipip_source, scipip_entry = external_baselines.resolve_external_baseline_request(
        "scipip-budget", config
    )
    virsci_source, virsci_entry = external_baselines.resolve_external_baseline_request(
        "virsci-budget", config
    )

    assert ai_source == "ai-researcher"
    assert ai_entry["ideas_n"] == 5
    assert ai_entry["expansion_count"] == 4
    assert ai_entry["use_seed_filter"] is True
    assert scipip_source == "scipip"
    assert scipip_entry["budget_scaled"] is True
    assert scipip_entry["candidate_expansion_count"] == 2
    assert virsci_source == "virsci"
    assert virsci_entry["discussion_turns"] == 6


def test_explicit_budget_alias_can_override_calibration_default() -> None:
    source_name, entry = external_baselines.resolve_external_baseline_request(
        "virsci-budget",
        {
            "virsci": {"execution_mode": "benchmark-fixed-topic", "discussion_turns": 3},
            "virsci-budget": {"discussion_turns": 7},
        },
    )

    assert source_name == "virsci"
    assert entry["discussion_turns"] == 7


def test_budget_methods_are_registered_separately() -> None:
    for method_name in ("ai-researcher-budget", "scipip-budget", "virsci-budget"):
        assert method_name in BASELINE_SPECS
        assert method_name in MAIN_METHOD_PLANS
        assert MAIN_METHOD_PLANS[method_name].baseline_name == method_name


def test_ai_researcher_budget_filters_five_seeds_to_four_expansions() -> None:
    config = {
        "ai-researcher": {
            "enabled": True,
            "execution_mode": "openai-compatible",
            "ideas_n": 4,
        }
    }

    graph = _graph()
    with (
        patch(
            "idea_graph.external_baselines._build_ai_researcher_openai_backend",
            return_value=_backend(),
        ),
        patch(
            "idea_graph.baselines._llm_ai_researcher_guided_proposal",
            return_value=_proposal(),
        ) as run_proposal,
    ):
        external_baselines.run_external_baseline(
            graph,
            baseline_name="ai-researcher-budget",
            external_config=config,
        )

    baseline = run_proposal.call_args.args[1]
    assert baseline.name == "ai-researcher-budget"
    assert baseline.candidate_count == 5
    assert baseline.expansion_count == 4
    assert baseline.use_seed_filter is True
    assert graph.metadata["external_baseline_budget_scaled"] is True


def test_seed_selection_keeps_valid_unique_indices_and_fills_missing_slots() -> None:
    selected = _resolve_selected_seed_indices(
        {"selected_indices": ["3", 3, 99, "bad", 1]},
        total_count=5,
        selection_count=4,
    )

    assert selected == [3, 1, 0, 2]


def test_scipip_budget_expands_two_candidates_before_synthesis() -> None:
    stage_payloads = {
        "SciPIPDecomposition": {
            "research_problem": "A measurable reliability gap.",
            "rationales": ["Current methods are insufficient."],
            "reference_inspirations": [],
            "integrated_direction": "Use structured reliability checks.",
            "experiment_axes": ["robustness"],
            "candidate_title": "Reliable Proposal Generation",
        },
        "SciPIPInspiration": {
            "brainstorm": ["Use independent mechanism and feasibility branches."],
            "reference_inspirations": [],
            "candidate_directions": ["Calibrated multi-stage proposal generation."],
        },
        "SciPIPIdeaIntegration": {
            "candidate_ideas": [
                {
                    "title": "Structured Reliability Checks",
                    "hypothesis": "Structured checks improve proposal reliability.",
                    "method": "Generate and integrate independently grounded candidates.",
                    "evaluation": "Measure reliability and proposal quality.",
                },
                {
                    "title": "Calibrated Proposal Search",
                    "hypothesis": "Calibrated search improves proposal reliability.",
                    "method": "Search over independently grounded candidates.",
                    "evaluation": "Measure calibration and proposal quality.",
                }
            ]
        },
        "SciPIPCandidateExpansion": {
            "title": "Expanded Candidate",
            "problem": "Scientific proposal generators can be unreliable.",
            "existing_methods": "Current pipelines use shallow synthesis.",
            "motivation": "Structured candidate expansion may improve reliability.",
            "hypothesis": "Candidate expansion improves proposal reliability.",
            "method": "Expand one integrated candidate into a detailed study.",
            "evaluation": "Evaluate proposal quality and robustness.",
            "significance": "The study tests a concrete scaling strategy.",
            "caveats": "Additional stages consume more tokens.",
        },
        "SciPIPIdeaSynthesis": {
            "title": "Reliable Proposal Generation",
            "problem": "Scientific proposal generators can be unreliable.",
            "existing_methods": "Current pipelines use shallow synthesis.",
            "motivation": "More structured integration may improve reliability.",
            "hypothesis": "Native SciPIP stages improve proposal reliability.",
            "method": "Decompose, inspire, integrate, and synthesize.",
            "evaluation": "Evaluate proposal quality and robustness.",
            "significance": "The study tests a concrete scaling strategy.",
            "caveats": "Additional stages consume more tokens.",
        },
    }
    observed_roles: list[str] = []

    def fake_json_object(*args, **kwargs):
        role = str(kwargs["role"])
        observed_roles.append(role)
        return stage_payloads[role], {"role": role}

    with tempfile.TemporaryDirectory() as temp_dir:
        repo_root = Path(temp_dir) / "SciPIP"
        (repo_root / "src").mkdir(parents=True)
        (repo_root / "src" / "generator.py").write_text("print('ok')\n", encoding="utf-8")
        config = {
            "scipip": {
                "enabled": True,
                "execution_mode": "openai-compatible",
                "repo_path": str(repo_root),
            }
        }

        with (
            patch(
                "idea_graph.external_baselines._build_openai_compatible_backend",
                return_value=_backend(),
            ),
            patch("idea_graph.baselines._llm_json_object", side_effect=fake_json_object),
        ):
            proposal = external_baselines.run_external_baseline(
                _graph(),
                baseline_name="scipip-budget",
                external_config=config,
            )

    assert proposal.title == "Reliable Proposal Generation"
    assert observed_roles == [
        "SciPIPDecomposition",
        "SciPIPInspiration",
        "SciPIPIdeaIntegration",
        "SciPIPCandidateExpansion",
        "SciPIPCandidateExpansion",
        "SciPIPIdeaSynthesis",
    ]


def test_virsci_budget_cycles_roles_for_six_discussion_turns() -> None:
    turns = external_baselines.virsci_discussion_turn_specs(6)

    assert [turn[0] for turn in turns] == [
        "ScientistAlpha",
        "ScientistBeta",
        "ScientistGamma",
        "ScientistAlpha",
        "ScientistBeta",
        "ScientistGamma",
    ]
    assert [turn[2] for turn in turns] == [1, 1, 1, 2, 2, 2]
    assert "reassess" in turns[3][1].lower()
