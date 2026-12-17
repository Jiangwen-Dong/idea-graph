from __future__ import annotations

from io import BytesIO
import json
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlparse

import pytest

from idea_graph.agent_backend import (
    OpenAICompatibleCollaborationBackend,
    SeedDraft,
    SeedSupportDraft,
    _action_user_prompt,
    _dynamic_allowed_actions,
    _normalize_action_payload,
    _synthesis_user_prompt,
)
from idea_graph.baselines import run_baseline_experiment
from idea_graph.engine import create_edge, llm_action_alignment_error, make_action, run_experiment, validate_action
from idea_graph.evaluation import evaluate_graph
from idea_graph.instances import ExperimentInstance
from idea_graph.io import write_run_artifacts
from idea_graph.llm import ChatCompletionResult
from idea_graph.paper_tools import PaperTools, paper_evidence, prior_work_summary, strip_writer_citations
from idea_graph.schema import ROLE_NAMES
from idea_graph.settings import OpenAICompatibleSettings


def _work(index=1, title="Prior study", doi="10.1234/a"):
    return {
        "id": f"https://openalex.org/W{index}",
        "doi": f"https://doi.org/{doi}" if doi else None,
        "title": title,
        "publication_year": 2022,
        "abstract_inverted_index": {
            "networks.": [3], "We": [0, 4], "calibrate": [1],
            "graph": [2], "test": [5], "accuracy.": [6],
        },
    }


def _response(data):
    return BytesIO(json.dumps(data).encode())


def test_search_and_read_are_bounded_deduplicated_and_citable(monkeypatch):
    requests = []

    def fetch(request, *, timeout):
        requests.append(request.full_url)
        assert 0 < timeout <= 15
        return _response({"results": [
            _work(), _work(2, "Other edition"), _work(3, "Prior Study!", "10.1234/b"),
            _work(4, "Another study", ""),
        ]})

    monkeypatch.setattr("idea_graph.paper_tools.urlopen", fetch)
    tools = PaperTools()
    assert tools.search_papers("GNN & calibration", role="NoveltyExaminer") == ["P1", "P2"]
    assert tools.search_papers("gnn &  calibration", role="Other") == ["P1", "P2"]
    assert tools.search_papers("distribution shift", role="Other") == ["P1", "P2"]
    assert not tools.search_papers("third query", role="Other")
    assert len(requests) == 2
    assert parse_qs(urlparse(requests[0]).query)["search"] == ["GNN & calibration"]
    assert tools.papers["P1"].url == "https://doi.org/10.1234/a"
    assert tools.papers["P2"].url == "https://openalex.org/W4"
    assert tools.read_paper("P1")["passages"] == {1: "We calibrate graph networks.", 2: "We test accuracy."}
    with pytest.raises(ValueError, match="Unknown"):
        tools.read_paper("https://example.org/paper")
    assert len(requests) == 2
    comparison = {"passage": 2, "contribution": "We test accuracy.", "overlap": "Shared task", "difference": "New split"}
    with pytest.raises(ValueError, match="Read the paper"):
        tools.record_comparison("P2", comparison)
    for passage in (-1, True, 3, "second"):
        with pytest.raises(ValueError, match="numbered passage"):
            tools.record_comparison("P1", {**comparison, "passage": passage})
    with pytest.raises(ValueError, match="third person"):
        tools.record_comparison("P1", {**comparison, "contribution": "We invented a new metric."})
    tools.record_comparison("P1", {**comparison, "paper_id": "P2", "evidence": "Invented finding"})
    with pytest.raises(ValueError, match="already"):
        tools.record_comparison("P1", comparison)
    assert len(tools.comparisons) == 1
    assert tools.comparisons[0]["paper_id"] == "P1"
    assert tools.comparisons[0]["evidence"] == "We test accuracy."
    assert prior_work_summary(tools.report()) == "“We test accuracy” [P1]."
    assert tools.report()["status"] == "reviewed"


def test_rate_limit_uses_crossref_without_leaking_key(monkeypatch):
    def fetch(request, *, timeout):
        if request.host == "api.openalex.org":
            assert "secret" in request.full_url
            raise HTTPError(request.full_url, 429, "secret", {}, None)
        assert request.host == "api.crossref.org"
        assert "secret" not in request.full_url
        return _response({"message": {"items": [
            {"DOI": "10.4567/X", "title": ["Study"], "published": {"date-parts": [[2020]]},
             "abstract": "<jats:p>Study of A &amp; B.</jats:p>"},
            {"DOI": "invalid", "title": ["Bad result"]},
        ]}})

    monkeypatch.setenv("OPENALEX_API_KEY", "secret")
    monkeypatch.setattr("idea_graph.paper_tools.urlopen", fetch)
    tools = PaperTools()
    assert tools.search_papers("query", role="NoveltyExaminer") == ["P1"]
    assert tools.papers["P1"].abstract == "Study of A & B."
    assert tools.papers["P1"].year == 2020
    assert tools.papers["P1"].url == "https://doi.org/10.4567/x"
    assert "secret" not in json.dumps(tools.report())
    assert tools.errors == ["openalex: HTTP 429"]


def test_repeated_reads_are_cached_and_cannot_exceed_the_abstract_budget(monkeypatch):
    records = [_work(i, f"Study {i}", f"10.1234/{i}") for i in range(1, 5)]
    monkeypatch.setattr("idea_graph.paper_tools.urlopen", lambda *a, **kw: _response({"results": records}))
    tools = PaperTools()
    ids = tools.search_papers("calibration", role="NoveltyExaminer")
    for pid in ids[:3]:
        assert tools.read_paper(pid) == tools.read_paper(pid)
    with pytest.raises(ValueError, match="budget"):
        tools.read_paper(ids[3])
    assert tools.read_ids == ["P1", "P2", "P3"]
    assert sum(c["tool"] == "read_paper" for c in tools.calls) == 3
    assert tools.report()["status"] == "retrieved"


@pytest.mark.parametrize("status", ["no_results", "unavailable"])
@pytest.mark.parametrize("protocol", ["parallel_graph_v2", "sequential_v1"])
def test_no_papers_is_not_a_novelty_finding(monkeypatch, status, protocol):
    def fetch(request, *, timeout):
        if status == "unavailable":
            raise TimeoutError("offline")
        return _response({"results": [], "message": {"items": []}})

    monkeypatch.setattr("idea_graph.paper_tools.urlopen", fetch)
    graph = run_experiment(
        "attention", [], paper_search=True, max_rounds=3, stop_when_mature=False,
        metadata={"runtime_protocol": protocol},
    )
    report = graph.metadata["paper_search"]
    assert graph.final_proposal
    assert report["status"] == status
    assert not report["comparisons"]
    assert not paper_evidence(graph.metadata)
    assert "cannot establish" in report["limitation"]
    assert "unresolved" in graph.final_proposal.existing_methods
    assert not next(m for m in evaluate_graph(graph).metrics if m.key == "novelty").available
    assert "attach_evidence" not in _dynamic_allowed_actions(graph, "Round2", "NoveltyExaminer")
    assert not any(a.kind == "attach_evidence" for a in graph.actions)
    with pytest.raises(ValueError, match="No paper was read"):
        _normalize_action_payload(
            graph, role="NoveltyExaminer", kind="attach_evidence", target_ids=["N001"],
            payload={"evidence": "Fabricated support"}, rationale="",
        )


def test_grouped_citations_check_every_reference():
    payload = {"method": "Shared techniques [P1, p2]."}
    strip_writer_citations(payload, ["P1", "P2"])
    assert payload["method"] == "Shared techniques."
    with pytest.raises(ValueError, match="unreviewed"):
        strip_writer_citations({"evaluation": "Compare with [P1, P9]."}, ["P1"])


@pytest.mark.parametrize("draft", ["Unsupported attribution.", "Another unrelated method also did this [P1]."])
def test_only_single_paper_reviews_supply_cited_claims(monkeypatch, draft):
    monkeypatch.setattr("idea_graph.paper_tools.urlopen", lambda *a, **kw: _response({"results": [_work()]}))
    graph = run_experiment("Graph calibration", [], paper_search=True, max_rounds=1)
    graph.metadata["paper_search"]["comparisons"] = [{
        "paper_id": "P1", "passage": 1, "evidence": "We calibrate graph networks.",
        "contribution": "The authors calibrate graph networks.",
        "overlap": "Both methods calibrate graph networks.", "difference": "Compare held-out splits.",
    }]
    payload = {
        "title": "Calibration on shifted graphs", "problem": "Uncertain predictions.",
        "existing_methods": draft, "method": "Calibrate the graph [P1].",
        "evaluation": "Compute calibration error.", "motivation": "Estimate risk under shift.",
    }
    backend = OpenAICompatibleCollaborationBackend(OpenAICompatibleSettings("unused", "test", "test"))

    def reply(*, role, messages):
        if role == "NoveltyExaminer":
            raise RuntimeError("Final comparison unavailable")
        return ChatCompletionResult(json.dumps(payload), "test", {})

    monkeypatch.setattr(backend, "_chat", reply)
    proposal = backend.synthesize_final_proposal(graph, graph.final_subgraph)
    assert proposal.existing_methods == "The authors calibrate graph networks [P1]."
    assert "[P1]" not in proposal.method
    assert proposal.title == payload["title"]
    assert proposal.motivation == payload["motivation"]
    assert graph.metadata["final_synthesis_trace"]["existing_methods_source"] == "paper_search"
    assert "Final comparison failed for P1" in graph.metadata["paper_search"]["errors"][0]


def test_legacy_repair_accepts_verified_novelty_evidence_while_other_nodes_need_repair(monkeypatch):
    monkeypatch.setattr("idea_graph.paper_tools.urlopen", lambda *a, **kw: _response({"results": [_work()]}))
    graph = run_experiment("Graph calibration", [], paper_search=True, max_rounds=1)
    novelty = next(n for n in graph.active_nodes() if n.type == "NoveltyClaim")
    other_nodes = [n.id for n in graph.active_nodes() if n.id != novelty.id]
    for edge in graph.edges:
        if edge.relation == "contradicts":
            edge.resolved = True
    create_edge(
        graph, source_id=other_nodes[0], relation="contradicts", target_id=other_nodes[1],
        role="FeasibilityCritic", branch_id=novelty.branch_id,
    )
    action = make_action(
        graph, round_name="Round2", role="NoveltyExaminer", kind="attach_evidence", target_ids=[novelty.id],
        payload={"branch_id": novelty.branch_id, "evidence": "[P1] We calibrate graph networks. We test accuracy."},
    )
    validate_action(graph, action)
    assert llm_action_alignment_error(graph, "Round2", action) is None
    action.payload.update(paper_id="P9", evidence="[P9] Invented finding")
    with pytest.raises(ValueError, match="abstract passage"):
        validate_action(graph, action)
    assert llm_action_alignment_error(graph, "Round2", action)


def test_search_is_opt_in_and_forbidden_in_closed_benchmarks(monkeypatch):
    monkeypatch.setattr("idea_graph.paper_tools.urlopen", lambda *a, **kw: pytest.fail("unexpected request"))
    forged = {"paper_search": {"read_ids": ["P1"], "papers": {}}}
    graph = run_experiment("topic", ["paper"], metadata=forged, max_rounds=1)
    assert "paper_search" not in graph.metadata
    for metadata in ({"benchmark": "liveideabench"}, {"io_mode": "benchmark"}, {"benchmark_mode": True}):
        with pytest.raises(ValueError, match="assistant"):
            run_experiment("topic", ["paper"], metadata=metadata, paper_search=True)
    instance = ExperimentInstance("n", "topic", ["paper"], "")
    with pytest.raises(ValueError, match="evolving-graph"):
        run_baseline_experiment(instance, baseline_name="direct", paper_search=True)


def test_partial_seed_failure_does_not_duplicate_branches():
    class FailingBackend:
        name = "fake"

        def generate_seed(self, graph, role):
            if role == ROLE_NAMES[2]:
                raise RuntimeError("late failure")
            return SeedDraft("Problem", "partial seed", 0.7, [SeedSupportDraft("Method", "support", 0.6)])

        def choose_action(self, graph, round_name, role):
            raise RuntimeError("no action")

        def synthesize_final_proposal(self, graph, subgraph):
            raise RuntimeError("no proposal")

    graph = run_experiment("topic", ["paper"], collaboration_backend=FailingBackend(), max_rounds=1)
    assert graph.metadata["seed_generation_error"] == "late failure"
    assert [branch.role for branch in graph.branches.values()] == list(ROLE_NAMES)
    assert all(node.text != "partial seed" for node in graph.nodes.values())


@pytest.mark.parametrize("protocol", ["parallel_graph_v2", "sequential_graph_v2"])
def test_tool_requests_flow_through_review_graph_and_saved_proposal(monkeypatch, tmp_path, protocol):
    queries = []

    def fetch(request, *, timeout):
        queries.append(parse_qs(urlparse(request.full_url).query)["search"][0])
        return _response({"results": [_work(), _work(2, "Held out target", "10.1234/c")]})

    def reply(*, role, messages):
        system = messages[0]["content"]
        request = json.loads(messages[1]["content"])
        if "tool_request" in request:
            kind = dict(zip(ROLE_NAMES, ["Hypothesis", "Risk", "NoveltyClaim", "EvalPlan", "Problem"]))[role]
            data = {
                "anchor": {"type": kind, "text": f"Calibrate graph networks for {kind}."},
                "support_nodes": [{"type": "Method", "text": f"Check calibration for {role}."}],
                "search_papers": {"query": f"network calibration {role}"},
            }
        elif "search_results" in request:
            assert role == "NoveltyExaminer"
            assert [p["paper_id"] for p in request["search_results"]] == ["P1"]
            data = {"read_paper": ["P1"]}
        elif "read_paper_result" in request:
            assert request["read_paper_result"]["passages"]["1"] == "We calibrate graph networks."
            passage = "9" if len(messages) == 2 else "1"
            data = {"passage": passage, "contribution": "The authors calibrate graph networks.",
                    "overlap": "Calibration", "difference": "New validation split."}
        elif "final_idea" in request:
            assert role == "NoveltyExaminer"
            assert request["published_paper"]["title"] == "Prior study"
            assert request["final_idea"]["title"] == "Graph calibration"
            assert request["final_idea"]["method"]
            data = {"overlap": "Both assess graph calibration.", "difference": "The final method changes the split.",
                    "test": "Compare accuracy on the same graph split."}
        elif "allowed_actions" in request:
            view = request["focused_view"]
            assert "prior_work_review" in request
            if role == "NoveltyExaminer" and request["round"] == "Round2":
                node = next(n for n in view["nodes"] if n["type"] == "NoveltyClaim")
                data = {
                    "kind": "attach_evidence", "target_ids": [node["id"]],
                    "payload": {"paper_id": "P1", "evidence": "Model invented finding"},
                }
            elif request["round"] == "Round1" and role in {"ImpactReframer", "MechanismProposer"}:
                data = {"kind": "add_support_edge", "target_ids": ["N001", "N003"], "payload": {}}
            else:
                data = {"kind": "skip", "target_ids": [], "payload": {}}
        else:
            assert "synthesis" in system
            assert "We test accuracy." in request["prior_work_review"]["abstracts"][0]["abstract"]
            # The first response cites a nonexistent source. The second fixes the citation.
            pid = "P999" if len(messages) == 2 else "P1"
            data = {
                "title": "Graph calibration", "problem": "Networks can be miscalibrated.",
                "existing_methods": f"Graph calibration was studied [{pid}].",
                "method": "Calibrate graph networks.", "evaluation": "Measure accuracy.",
            }
        return ChatCompletionResult(json.dumps(data), "test", {})

    monkeypatch.setattr("idea_graph.paper_tools.urlopen", fetch)
    backend = OpenAICompatibleCollaborationBackend(OpenAICompatibleSettings("unused", "test", "test"))
    monkeypatch.setattr(backend, "_chat", reply)
    graph = run_experiment(
        "Graph calibration", [], paper_search=True, collaboration_backend=backend,
        metadata={"runtime_protocol": protocol, "target_paper": "Held out target"},
        max_rounds=2, stop_when_mature=False,
    )
    assert len(graph.utility_history) == len(graph.round_summaries) == 2
    assert queries == ["network calibration NoveltyExaminer", "network calibration MechanismProposer"]
    assert graph.metadata["paper_search"]["status"] == "reviewed"
    assert not graph.metadata["paper_search"]["errors"]
    assert next(t for t in graph.metadata["agent_traces"] if t["stage"] == "novelty_review")["attempt"] == 2
    assert not any(t.get("fallback_action") for t in graph.metadata["agent_traces"])
    assert not graph.metadata.get("final_synthesis_error")
    assert graph.metadata["final_synthesis_trace"]["attempt"] == 2
    assert "P999" not in graph.final_proposal.existing_methods
    assert "[P1]" in graph.final_proposal.existing_methods
    assert len([e for e in graph.edges if (e.source_id, e.target_id, e.relation) == ("N001", "N003", "supports")]) == 1
    attached = next(a for a in graph.actions if a.kind == "attach_evidence")
    assert attached.payload["evidence"] == "[P1] We calibrate graph networks."
    assert attached.payload["paper_id"] == "P1"
    prompt = json.loads(_action_user_prompt(graph, "Round3", "NoveltyExaminer"))
    unused = prompt["action_requirements"]["attach_evidence"]["unused_papers_by_novelty_claim"]
    assert unused[attached.target_ids[0]] == []
    assert "Held out target" not in _action_user_prompt(graph, "Round2", "NoveltyExaminer")
    assert "Held out target" not in _synthesis_user_prompt(graph, graph.final_subgraph)
    with pytest.raises(ValueError, match="paper read"):
        _normalize_action_payload(
            graph, role="NoveltyExaminer", kind="attach_evidence", target_ids=attached.target_ids,
            payload={"paper_id": "P99", "evidence": "fabricated"}, rationale="",
        )
    instance = ExperimentInstance("calibration", graph.topic, [], "")
    run_dir = write_run_artifacts(graph, output_root=tmp_path, instance=instance)
    report = json.loads((run_dir / "paper_search.json").read_text(encoding="utf-8"))
    assert report["comparisons"][0]["evidence"] in report["papers"]["P1"]["abstract"]
    assert report["comparisons"][0]["difference"] == "New validation split."
    assert report["comparisons"][0]["final_review"]["test"] == "Compare accuracy on the same graph split."
    final_trace = next(t for t in graph.metadata["agent_traces"] if t["stage"] == "final_novelty_review")
    assert json.loads(final_trace["request_messages"][1]["content"])["final_idea"]["method"] == graph.final_proposal.method
    markdown = (run_dir / "final_proposal.md").read_text(encoding="utf-8")
    assert "https://doi.org/10.1234/a" in markdown
    assert "The final method changes the split." in markdown
    assert "Compare accuracy on the same graph split." in markdown
    assert "We calibrate graph networks." in markdown
    assert "The authors calibrate graph networks [P1]." in markdown
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["paper_search"]["paper_count"] == 1
    novelty = next(m for m in summary["idea_evaluation"]["metrics"] if m["key"] == "novelty")
    assert novelty["available"] and novelty["signals"]["reference_gap"] < 1
