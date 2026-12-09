import json
from datetime import datetime, timezone

import pytest

from rehab_minillm.evidence import build_index, get_passage, search_index
from rehab_minillm.rehabevidence import adjudicate, evidence_packet, retrieval_benchmark

NOW = datetime(2026, 12, 9, tzinfo=timezone.utc)


def rows_file(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def record(identifier, text, **extra):
    return {
        "id": identifier, "title": identifier, "source": "synthetic test fixtures",
        "source_url": "https://example.org/" + identifier, "license_verified": "CC0",
        "retrieved_at": "2026-12-01T00:00:00Z", "text": text,
        "publication_status": "current", "reviewed_by": "fixture reviewer",
        "review_source_url": "https://example.org", "reviewed_at": "2026-12-01T00:00:00Z",
        "source_family_id": identifier, **extra,
    }


@pytest.fixture
def index(tmp_path):
    source = rows_file(tmp_path / "source.jsonl", [
        record("a", "Synthetic stroke robot activity evidence."),
        record("b", "Synthetic stroke robot activity comparison."),
        record("c", "Synthetic stroke gait evidence.", publication_status="retracted"),
    ])
    path = tmp_path / "index.sqlite3"
    build_index([source], path)
    return path


def annotation(item, identifier, direction):
    return {
        "id": identifier, "citation_id": item["citation_id"],
        "claim": "Synthetic claim for testing only.", "quote": item["passage"],
        "quote_start": 0, "reviewer": "synthetic reviewer",
        "reviewed_at": "2026-12-01T00:00:00Z", "population": "stroke",
        "intervention": "robot", "comparator": "usual care", "outcome": "test score",
        "outcome_domain": "activity", "timepoint": "week 4", "setting": "clinic",
        "direction": direction, "study_design": "randomised_trial",
        "risk_of_bias": "low", "support": "supported", "appraisal_rationale": "test fixture",
    }


def test_packets_preserve_held_sources_and_distinguish_any_all(index):
    any_packet = evidence_packet(index, "stroke robot", as_of=NOW)
    all_packet = evidence_packet(index, "stroke robot", as_of=NOW, match_mode="all")
    assert len(any_packet["evidence"]) == 3
    assert len(all_packet["evidence"]) == 2
    held = next(item for item in any_packet["evidence"] if item["document"]["id"] == "c")
    assert held["source_review"]["status"] == "HOLD"
    assert not any_packet["external_verification_performed"]


def test_exact_citations_and_scoped_disagreement(index):
    items = search_index(index, "robot", match_mode="all")["evidence"]
    a = annotation(items[0], "one", "favours_intervention")
    b = annotation(items[1], "two", "no_clear_difference")
    report = adjudicate(index, [a, b], as_of=NOW)
    assert len(report["potential_disagreements"]) == 1
    assert not report["automated_semantic_verification"]
    assert report["annotations"][0]["quote_match"]
    assert get_passage(index, a["citation_id"])["passage"] == a["quote"]
    assert not adjudicate(index, [a, {**b, "timepoint": "week 12"}], as_of=NOW)[
        "potential_disagreements"
    ]
    assert not adjudicate(index, [a, {**b, "support": "pending"}], as_of=NOW)[
        "potential_disagreements"
    ]


def test_fabricated_citation_and_wrong_quote_are_rejected(index):
    item = search_index(index, "robot")["evidence"][0]
    row = annotation(item, "one", "unclear")
    with pytest.raises(ValueError, match="Unknown citation"):
        adjudicate(index, [{**row, "citation_id": "invented"}], as_of=NOW)
    with pytest.raises(ValueError, match="Quote does not match"):
        adjudicate(index, [{**row, "quote": "invented"}], as_of=NOW)


def test_retrieval_metrics_and_no_relevant_cases(index, tmp_path):
    bench = rows_file(tmp_path / "bench.jsonl", [
        {"id": "q1", "query": "robot", "relevant_document_ids": ["a", "b"]},
        {"id": "q2", "query": "unfindable", "relevant_document_ids": []},
    ])
    report = retrieval_benchmark(index, bench, k=2)
    assert report["macro_recall_at_k"] == 1
    assert report["macro_precision_at_k"] == 1
    assert report["mrr_at_k"] == 1
    assert report["no_relevant_case_result_rate"] == 0
    assert not report["independent_review_verified"]


def test_high_risk_and_stale_annotations_are_held(index):
    item = search_index(index, "robot")["evidence"][0]
    row = annotation(item, "one", "unclear")
    result = adjudicate(index, [{**row, "risk_of_bias": "high"}], as_of=NOW)
    assert result["annotations"][0]["status"] == "HOLD"
    assert adjudicate(index, [row], as_of=NOW, max_age_days=1)["annotations"][0][
        "status"
    ] == "HOLD"



def test_empty_packet_still_checks_review_date(index):
    with pytest.raises(ValueError, match="timezone-aware"):
        evidence_packet(index, "unfindable", as_of=datetime(2026, 12, 9))


def test_unknown_scope_not_treated_as_comparable(index):
    items = search_index(index, "robot")["evidence"]
    a = annotation(items[0], "one", "favours_intervention")
    b = annotation(items[1], "two", "favours_comparator")
    assert not adjudicate(index, [
        {**a, "timepoint": "unknown"}, {**b, "timepoint": "unknown"},
    ], as_of=NOW)["potential_disagreements"]
