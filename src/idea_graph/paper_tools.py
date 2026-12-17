"""Bounded, run-local literature tools. Only keyword searches leave the process."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from html import unescape
from http.client import HTTPException
import json
import os
import re
from typing import Any
from urllib.error import HTTPError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen


MAX_SEARCHES = 2
RESULTS_PER_SEARCH = 4
MAX_READS = 3
SEARCH_LIMITATION = (
    "This is a limited search of titles and abstracts. It cannot establish that an idea is novel."
)


def _text(value: Any, limit: int) -> str:
    if not isinstance(value, str):
        return ""
    return " ".join(unescape(re.sub(r"<[^>]*>", " ", value)).split())[:limit].strip()


def _title_key(title: str) -> str:
    return "".join(c for c in title.casefold() if c.isalnum())


def review_notes(review: dict[str, Any], *, fields: tuple[str, ...]) -> dict[str, str]:
    notes = {name: _text(review.get(name), 400) for name in fields}
    if any(not text or re.search(r"\bP\d+\b", text, re.I) for text in notes.values()):
        raise ValueError(f"Provide one sentence per field ({', '.join(fields)}) without paper IDs.")
    return notes


def _doi(value: Any) -> str:
    doi = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", _text(value, 300), flags=re.I)
    return doi.lower() if re.fullmatch(r"10\.\d{4,9}/\S+", doi) else ""


@dataclass(frozen=True)
class Paper:
    source: str
    source_id: str
    title: str
    year: int | None
    doi: str
    abstract: str

    @property
    def url(self) -> str:
        if self.doi:
            return "https://doi.org/" + quote(self.doi, safe="/")
        return "https://openalex.org/" + self.source_id

    def passages(self) -> list[str]:
        # The model selects a passage number. The text always comes from the source.
        return [s[:600] for s in re.split(r"(?<=[.!?])\s+", self.abstract) if s][:12]


def _openalex_paper(row: dict[str, Any]) -> Paper | None:
    work_id = _text(row.get("id"), 80).rsplit("/", 1)[-1]
    title = _text(row.get("title"), 400)
    index = row.get("abstract_inverted_index")
    if not re.fullmatch(r"W[0-9]+", work_id) or not title or not isinstance(index, dict):
        return None
    words = {
        pos: word
        for word, positions in index.items() if isinstance(positions, list)
        for pos in positions if type(pos) is int and 0 <= pos < 1000
    }
    abstract = _text(" ".join(words[pos] for pos in sorted(words)), 4000)
    if not abstract:
        return None
    year = row.get("publication_year")
    return Paper("openalex", work_id, title, year if type(year) is int else None, _doi(row.get("doi")), abstract)


def _crossref_paper(row: dict[str, Any]) -> Paper | None:
    doi = _doi(row.get("DOI"))
    titles = row.get("title")
    title = _text(titles[0], 400) if isinstance(titles, list) and titles else ""
    abstract = _text(row.get("abstract"), 4000)
    if not title or not doi or not abstract:
        return None
    try:
        year = row["published"]["date-parts"][0][0]
    except (KeyError, IndexError, TypeError):
        year = None
    return Paper("crossref", doi, title, year if type(year) is int else None, doi, abstract)


def _fetch_papers(provider: str, query: str) -> list[Paper]:
    if provider == "openalex":
        endpoint = "https://api.openalex.org/works"
        params = {
            "search": query,
            "filter": "is_retracted:false,type:article|preprint,has_abstract:true",
            "select": "id,doi,title,publication_year,abstract_inverted_index",
            "per_page": str(RESULTS_PER_SEARCH),
        }
        if os.getenv("OPENALEX_API_KEY"):
            params["api_key"] = os.environ["OPENALEX_API_KEY"]
        parse = _openalex_paper
    else:
        endpoint = "https://api.crossref.org/works"
        params = {
            "query.bibliographic": query,
            "filter": "has-abstract:true",
            "select": "DOI,title,published,abstract",
            "rows": str(RESULTS_PER_SEARCH),
        }
        parse = _crossref_paper
    request = Request(
        endpoint + "?" + urlencode(params),
        headers={"User-Agent": "idea-graph/0.1 (scientific literature search)", "Accept": "application/json"},
    )
    with urlopen(request, timeout=10) as response:
        payload = json.loads(response.read(2_000_000))
    rows = payload["results"] if provider == "openalex" else payload["message"]["items"]
    if not isinstance(rows, list):
        raise ValueError("Invalid literature search response")
    return [paper for row in rows[:RESULTS_PER_SEARCH] if isinstance(row, dict) and (paper := parse(row))]


class PaperTools:
    """Keep identifiers and evidence scoped to one experiment, outside parallel role calls."""

    def __init__(self, *, excluded_title: str = "") -> None:
        self._excluded_title = _title_key(excluded_title)
        self._queries: dict[str, list[str]] = {}
        self.papers: dict[str, Paper] = {}
        self.read_ids: list[str] = []
        self.calls: list[dict[str, Any]] = []
        self.errors: list[str] = []
        self.comparisons: list[dict[str, Any]] = []

    def search_papers(self, query: str, *, role: str) -> list[str]:
        """Search a short keyword query, retrying empty or failed searches at Crossref."""
        query = _text(query, 160)
        key = _title_key(query)
        if not key or key == self._excluded_title:
            return []
        if key in self._queries:
            return list(self._queries[key])
        if len(self._queries) >= MAX_SEARCHES:
            return []
        ids: list[str] = []
        self._queries[key] = ids
        for provider in ("openalex", "crossref"):
            call = {"tool": "search_papers", "role": role, "query": query, "provider": provider}
            self.calls.append(call)
            try:
                results = _fetch_papers(provider, query)
            except (OSError, HTTPException, ValueError, TypeError, KeyError) as exc:
                # Exception strings may contain the request URL and an API key.
                error = f"HTTP {exc.code}" if isinstance(exc, HTTPError) else type(exc).__name__
                self.errors.append(f"{provider}: {error}")
                call["error"] = error
                continue
            for paper in results:
                title_key = _title_key(paper.title)
                if not title_key or title_key == self._excluded_title:
                    continue
                paper_id = next((
                    pid for pid, other in self.papers.items()
                    if (paper.doi and paper.doi == other.doi)
                    or (paper.source == other.source and paper.source_id == other.source_id)
                    or _title_key(other.title) == title_key
                ), "")
                if not paper_id:
                    paper_id = f"P{len(self.papers) + 1}"
                    self.papers[paper_id] = paper
                if paper_id not in ids:
                    ids.append(paper_id)
            call["paper_ids"] = list(ids)
            if ids:
                break
        return list(ids)

    def read_paper(self, paper_id: str) -> dict[str, Any]:
        """Return numbered abstract passages for a known hit. Never follow arbitrary URLs."""
        if paper_id not in self.papers:
            raise ValueError("Unknown paper ID")
        if paper_id not in self.read_ids:
            if len(self.read_ids) >= MAX_READS:
                raise ValueError("Paper reading budget exhausted")
            self.read_ids.append(paper_id)
            self.calls.append({"tool": "read_paper", "role": "NoveltyExaminer", "paper_id": paper_id})
        paper = self.papers[paper_id]
        return {
            "paper_id": paper_id, "title": paper.title, "year": paper.year,
            "passages": dict(enumerate(paper.passages(), start=1)),
        }

    def record_comparison(self, paper_id: str, review: dict[str, Any]) -> None:
        """Bind a model judgment to the work being read and the actual source passage."""
        if paper_id not in self.read_ids:
            raise ValueError("Read the paper before comparing it.")
        if any(item["paper_id"] == paper_id for item in self.comparisons):
            raise ValueError("This paper has already been compared.")
        passage = review.get("passage")
        # JSON object keys are strings, even when the source passage index is numeric.
        if isinstance(passage, str) and re.fullmatch(r"[0-9]{1,2}", passage.strip()):
            passage = int(passage)
        passages = self.papers[paper_id].passages()
        if type(passage) is not int or not 1 <= passage <= len(passages):
            raise ValueError(f"Select a numbered passage from 1 to {len(passages)}.")
        notes = review_notes(review, fields=("contribution", "overlap", "difference"))
        claim = notes["contribution"].rstrip(".")
        if not claim or (claim not in self.papers[paper_id].abstract
                         and re.search(r"^I\b|\b(we|our|ours|my)\b", claim, re.I)):
            raise ValueError("Summarize the published contribution in the third person.")
        self.comparisons.append({
            "paper_id": paper_id, "passage": passage, "evidence": passages[passage - 1],
            **notes,
        })

    def report(self) -> dict[str, Any]:
        status = "reviewed" if self.comparisons else "retrieved"
        if not self.papers:
            status = "unavailable" if self.errors else "no_results"
        return {
            "status": status, "limitation": SEARCH_LIMITATION,
            "calls": self.calls, "errors": self.errors,
            "papers": {pid: {**asdict(paper), "url": paper.url} for pid, paper in self.papers.items()},
            "read_ids": self.read_ids, "comparisons": self.comparisons,
        }


def paper_evidence(metadata: dict[str, Any]) -> list[dict[str, str]]:
    """Compact, source-backed candidates for the roles and final writer."""
    report = metadata.get("paper_search", {})
    papers = report.get("papers", {})
    comparisons = {c["paper_id"]: c for c in report.get("comparisons", [])}
    return [
        {
            "paper_id": pid, "title": papers[pid]["title"], "section": "abstract",
            "evidence": comparisons[pid]["evidence"] if pid in comparisons else papers[pid]["abstract"][:450],
        }
        for pid in report.get("read_ids", [])
    ]


def prior_work_summary(report: dict[str, Any]) -> str:
    """Only the review of an individual paper can supply the claim next to its ID."""
    if report["comparisons"]:
        statements = []
        for item in report["comparisons"]:
            pid = item["paper_id"]
            claim = item["contribution"].rstrip(".")
            if claim in report["papers"][pid]["abstract"]:
                claim = f"“{claim}”"
            statements.append(f"{claim} [{pid}].")
        return " ".join(statements)
    if report["read_ids"]:
        titles = [f"{report['papers'][pid]['title']} [{pid}]" for pid in report["read_ids"]]
        return "Retrieved papers for comparison include " + ", ".join(titles) + "."
    return "No retrieved abstracts were reviewed. Novelty remains unresolved."


def strip_writer_citations(payload: dict[str, Any], read_ids: list[str]) -> None:
    """Reserve citations for per-paper reviews. Retry if the writer relied on an unknown ID."""
    def remove(match: re.Match[str]) -> str:
        markers = re.split(r"\s*[,;]\s*", match[1].upper())
        if any(pid not in read_ids for pid in markers):
            raise ValueError("The proposal refers to an unreviewed paper. Use only supplied sources and omit IDs.")
        return ""

    for field_name, value in payload.items():
        if isinstance(value, str):
            payload[field_name] = re.sub(r"\s*\[\s*(P\d[^\]\n]*?)\s*\]", remove, value, flags=re.I).strip()
