"""Model-agnostic evidence packets, human annotations and retrieval evaluation.

No patient data, generated clinical answers, automatic GRADE ratings or medical advice.
All scientific assertions remain explicitly reviewer-supplied.
"""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime
from pathlib import Path

from .evidence import get_passage, search_index
from .integrity import file_sha256, read_rows, source_review

STUDY_DESIGNS = {
    "guideline", "systematic_review", "randomised_trial", "nonrandomised_trial",
    "observational", "case_report", "engineering", "other", "unknown",
}
RISK_LEVELS = {"low", "some_concerns", "high", "unclear", "not_applicable"}
OUTCOME_DOMAINS = {
    "body_function", "activity", "participation", "quality_of_life",
    "safety", "implementation", "engineering", "other",
}
DIRECTIONS = {"favours_intervention", "favours_comparator", "no_clear_difference", "unclear"}
SUPPORT_STATES = {"supported", "partial", "contradicted", "insufficient", "pending"}
SCOPE = (
    "population", "intervention", "comparator", "outcome", "outcome_domain",
    "timepoint", "setting",
)


def nonempty(row: dict, key: str) -> str:
    value = row.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Missing or invalid {key}")
    return value.strip()


def choice(row: dict, key: str, allowed: set[str]) -> str:
    value = nonempty(row, key)
    if value not in allowed:
        raise ValueError(f"Invalid {key}: {value}")
    return value


def unique_ids(rows: list[dict]) -> None:
    ids = [nonempty(row, "id") for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate IDs")


def evidence_packet(
    index: str | Path, query: str, *, as_of: datetime, limit: int = 10,
    match_mode: str = "any", max_age_days: int = 90,
) -> dict:
    """Enrich lexical results; keep held candidates visible rather than hide them."""
    if as_of.utcoffset() is None or max_age_days < 1:
        raise ValueError("Require timezone-aware as_of and positive max_age_days")
    packet = search_index(index, query, limit=limit, match_mode=match_mode)
    for item in packet["evidence"]:
        document = item["document"]
        item["source_review"] = source_review(
            document, as_of=as_of, max_age_days=max_age_days
        )
        design = document.get("study_design")
        item["study_design"] = design if design in STUDY_DESIGNS else "unknown"
        item["appraisal_status"] = "not_appraised"
    packet["research_only"] = True
    packet["eligible_for_review_count"] = sum(
        item["source_review"]["status"] == "METADATA_CURRENT"
        for item in packet["evidence"]
    )
    packet["external_verification_performed"] = False
    return packet


def adjudicate(
    index: str | Path, annotations: list[dict], *, as_of: datetime,
    max_age_days: int = 90,
) -> dict:
    """Validate curated claim annotations and flag scoped disagreements.

    Exact quote matching is mechanical. Support, risk of bias, study design and
    applicability are human judgements, not inferred from text by this module.
    """
    if not annotations:
        raise ValueError("At least one annotation is required")
    unique_ids(annotations)
    if as_of.utcoffset() is None or max_age_days < 1:
        raise ValueError("Require timezone-aware as_of and positive max_age_days")
    index_hash = file_sha256(index)
    output = []
    groups = defaultdict(list)
    snapshot = None
    for row in annotations:
        identifier = nonempty(row, "id")
        citation_id = nonempty(row, "citation_id")
        claim = nonempty(row, "claim")
        nonempty(row, "quote")
        quote = row["quote"]
        reviewer = nonempty(row, "reviewer")
        review_time = datetime.fromisoformat(nonempty(row, "reviewed_at").replace("Z", "+00:00"))
        if as_of.tzinfo is None or review_time.tzinfo is None or review_time > as_of:
            raise ValueError("Review timestamps must be timezone-aware and not future dated")
        passage = get_passage(index, citation_id)
        if snapshot is not None and snapshot != passage["index_corpus_sha256"]:
            raise ValueError("Evidence index changed during adjudication")
        snapshot = passage["index_corpus_sha256"]
        # Quote must be a literal substring. Require an explicit offset to disambiguate repeats.
        offset = row.get("quote_start")
        if type(offset) is not int or offset < 0:
            raise ValueError("quote_start must be a non-negative integer")
        if passage["passage"][offset:offset + len(quote)] != quote:
            raise ValueError(f"Quote does not match source passage: {identifier}")
        scope = {field: nonempty(row, field) for field in SCOPE}
        scope["outcome_domain"] = choice(row, "outcome_domain", OUTCOME_DOMAINS)
        support = choice(row, "support", SUPPORT_STATES)
        direction = choice(row, "direction", DIRECTIONS)
        design = choice(row, "study_design", STUDY_DESIGNS)
        risk = choice(row, "risk_of_bias", RISK_LEVELS)
        reason = nonempty(row, "appraisal_rationale")
        source_gate = source_review(
            passage["document"], as_of=as_of, max_age_days=max_age_days
        )
        reasons = list(source_gate["reasons"])
        if (as_of - review_time).total_seconds() > max_age_days * 86400:
            reasons.append("stale_annotation")
        if support != "supported":
            reasons.append("support_not_confirmed_by_reviewer")
        if risk in {"high", "unclear"}:
            reasons.append("risk_of_bias_requires_review")
        if design == "unknown":
            reasons.append("study_design_unknown")
        record = {
            "id": identifier, "citation_id": citation_id, "claim": claim, "quote": quote,
            "source_quote_start": passage["start_char"] + offset,
            "source_quote_end": passage["start_char"] + offset + len(quote),
            "document": passage["document"], "scope": scope, "direction": direction,
            "study_design": design, "risk_of_bias": risk, "support": support,
            "reviewer": reviewer, "reviewed_at": review_time.isoformat(),
            "appraisal_rationale": reason, "quote_match": True,
            "source_review": source_gate, "status": "HOLD" if reasons else "REVIEWED",
            "reasons": reasons,
        }
        output.append(record)
        # Only compare human-supported, current, eligible statements with identical scope.
        if (not reasons and direction != "unclear"
                and all(value.casefold() not in {"unknown", "unclear", "not reported"}
                        for value in scope.values())):
            key = tuple(" ".join(scope[field].casefold().split()) for field in SCOPE)
            groups[key].append(record)
    conflicts = []
    for key, records in sorted(groups.items()):
        # Same-paper outcomes are not independent disagreements. Different paper IDs
        # can still represent the same trial: require known, different family IDs.
        for i, a in enumerate(records):
            for b in records[i + 1:]:
                family_a = a["document"].get("source_family_id")
                family_b = b["document"].get("source_family_id")
                if (not family_a or not family_b or family_a == family_b
                        or a["document"]["id"] == b["document"]["id"]):
                    continue
                if a["direction"] != b["direction"]:
                    conflicts.append({
                        "scope": dict(zip(SCOPE, key)),
                        "annotation_ids": [a["id"], b["id"]],
                        "directions": [a["direction"], b["direction"]],
                        "status": "POTENTIAL_DISAGREEMENT_REVIEW_REQUIRED",
                    })
    if file_sha256(index) != index_hash:
        raise ValueError("Evidence index changed during adjudication")
    return {
        "schema_version": 1, "research_only": True, "index_corpus_sha256": snapshot,
        "index_file_sha256": index_hash,
        "annotations": output, "potential_disagreements": conflicts,
        "automated_semantic_verification": False, "external_verification_performed": False,
        "answer_generated": False,
        "limitations": [
            "Exact quote matching does not establish entailment.",
            "Study design and appraisal are reviewer-supplied, not automatic GRADE.",
            "Different directions are review flags, not proof of contradiction.",
            "Unknown scope or source family can conceal disagreements.",
        ],
    }


def retrieval_benchmark(
    index: str | Path, benchmark_path: str | Path, *, k: int = 10,
    match_mode: str = "any",
) -> dict:
    """Evaluate document-level rankings against declared, human-curated relevance IDs."""
    if not 1 <= k <= 50:
        raise ValueError("k must be between 1 and 50")
    index_hash = file_sha256(index)
    benchmark_hash = file_sha256(benchmark_path)
    rows = read_rows(benchmark_path)
    unique_ids(rows)
    cases = []
    snapshot = None
    for row in rows:
        query = nonempty(row, "query")
        relevant = row.get("relevant_document_ids")
        if not isinstance(relevant, list) or any(
            not isinstance(value, str) or not value.strip() for value in relevant
        ):
            raise ValueError("relevant_document_ids must be a list of non-empty strings")
        if len(relevant) != len(set(relevant)):
            raise ValueError("Duplicate relevant document IDs")
        packet = search_index(index, query, limit=k, match_mode=match_mode)
        if snapshot is not None and snapshot != packet["index_corpus_sha256"]:
            raise ValueError("Evidence index changed during benchmark")
        snapshot = packet["index_corpus_sha256"]
        retrieved = [item["document"]["id"] for item in packet["evidence"]]
        hits = set(relevant) & set(retrieved)
        first = next((i for i, doc in enumerate(retrieved, 1) if doc in hits), None)
        cases.append({
            "id": row["id"], "query": query, "relevant_document_ids": relevant,
            "retrieved_document_ids": retrieved, "answerable": bool(relevant),
            "recall_at_k": len(hits) / len(relevant) if relevant else None,
            "precision_at_k": len(hits) / k if relevant else None,
            "reciprocal_rank": 1 / first if first else 0.0,
            "no_relevant_case_returned_results": bool(retrieved) if not relevant else None,
        })
    positive = [case for case in cases if case["answerable"]]
    negative = [case for case in cases if not case["answerable"]]

    def mean(key: str) -> float | None:
        return sum(case[key] for case in positive) / len(positive) if positive else None

    if file_sha256(index) != index_hash or file_sha256(benchmark_path) != benchmark_hash:
        raise ValueError("Benchmark or evidence index changed during evaluation")
    return {
        "schema_version": 1, "benchmark_sha256": benchmark_hash,
        "index_file_sha256": index_hash,
        "index_corpus_sha256": snapshot, "k": k, "match_mode": match_mode,
        "cases": cases, "answerable_count": len(positive), "no_relevant_count": len(negative),
        "macro_recall_at_k": mean("recall_at_k"), "macro_precision_at_k": mean("precision_at_k"),
        "mrr_at_k": mean("reciprocal_rank"),
        "no_relevant_case_result_rate": (
            sum(case["no_relevant_case_returned_results"] for case in negative) / len(negative)
            if negative else None
        ),
        "independent_review_verified": False,
        "limitations": "Relevance labels are supplied; completeness and clinical validity unverified.",
    }
