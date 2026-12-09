"""Research-integrity primitives; no clinical or external source verification."""
from __future__ import annotations

import hashlib
import json
import re
import warnings
from datetime import datetime, timezone
from importlib.metadata import distributions
from pathlib import Path
from typing import Any


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def check_tokenizer_binding(
    payload: dict, actual: str | None, *, strict: bool = False
) -> str:
    expected = payload.get("tokenizer_sha256")
    if expected is not None:
        if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected):
            raise ValueError("Invalid checkpoint tokenizer SHA-256")
        if actual != expected:
            raise ValueError("Checkpoint tokenizer SHA-256 mismatch or missing tokenizer")
        if strict and payload.get("tokenizer_binding") != "bound":
            raise ValueError("Tokenizer ancestry unverified; strict mode refuses checkpoint")
        return payload.get("tokenizer_binding", "legacy_unverified")
    if strict:
        raise ValueError("Legacy checkpoint lacks a verified tokenizer binding")
    warnings.warn("Legacy checkpoint tokenizer identity is unverified", RuntimeWarning,
                  stacklevel=2)
    return "legacy_unverified"


def token_manifest_binding(train: Path, val: Path, tokenizer_sha: str) -> None:
    """Require token binaries to match the preparation manifest, not just their names."""
    if train.parent.resolve() != val.parent.resolve():
        raise ValueError("Training and validation binaries must share a preparation manifest")
    manifest = json.loads((train.parent / "token_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 1 or manifest.get("tokenizer_sha256") != tokenizer_sha:
        raise ValueError("Token preparation manifest tokenizer mismatch")
    for role, path in (("train", train), ("val", val)):
        if manifest["splits"][role]["sha256"] != file_sha256(path):
            raise ValueError(f"Token preparation manifest {role} binary mismatch")


def environment_snapshot() -> dict:
    """Record installed versions, not a portable or hash-locked environment."""
    return {
        "packages": sorted({f"{d.metadata['Name']}=={d.version}"
                            for d in distributions() if d.metadata.get("Name")}),
    }


def read_rows(path: str | Path) -> list[dict]:
    rows = []
    with Path(path).open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{number}: expected JSON object")
            rows.append(row)
    if not rows:
        raise ValueError(f"Empty input: {path}")
    return rows


def freeze_benchmark(path: str | Path) -> dict:
    """Freeze bytes and IDs; a hash does not establish independence or expert review."""
    rows = read_rows(path)
    ids = [r.get("id") for r in rows]
    if any(not isinstance(i, str) or not i.strip() for i in ids):
        raise ValueError("Benchmark requires non-empty string IDs")
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate benchmark IDs")
    if any(not isinstance(r.get("prompt"), str) or not r["prompt"].strip() for r in rows):
        raise ValueError("Benchmark requires non-empty prompts")
    return {"schema_version": 1, "sha256": file_sha256(path), "count": len(rows),
            "ids": ids, "review_status": "not_established"}


def verify_benchmark(path: str | Path, manifest: dict) -> None:
    actual = freeze_benchmark(path)
    if any(actual[k] != manifest.get(k) for k in ("schema_version", "sha256", "count", "ids")):
        raise ValueError("Frozen benchmark mismatch")


def source_keys(row: dict) -> set[str]:
    """Conservative exact identifiers; source-family IDs must be curator assigned."""
    keys = set()
    for field in ("id", "pmcid", "pmid", "doi", "source_family_id"):
        val = row.get(field)
        if val is None:
            continue
        if not isinstance(val, (str, int)) or not str(val).strip():
            raise ValueError(f"Invalid source identifier: {field}")
        value = str(val).strip().casefold()
        if field == "doi":
            value = re.sub(r"^(https?://(dx\.)?doi\.org/|doi:\s*)", "", value)
        keys.add(field + ":" + value)
    if not keys:
        raise ValueError("Missing source identifiers")
    text = row.get("text")
    if isinstance(text, str) and text.strip():
        normal = " ".join(text.casefold().split())
        keys.add("text:" + hashlib.sha256(normal.encode()).hexdigest())
    if row.get("content_sha256"):
        digest = row["content_sha256"]
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", digest):
            raise ValueError("Invalid content_sha256")
        keys.add("content:" + digest.lower())
    return keys


def audit_overlap(exposed: list[str | Path], heldout: list[str | Path]) -> dict:
    """Compare declared exposure manifests against held-out sources; not semantic dedup."""
    if not exposed or not heldout:
        raise ValueError("Both exposure and held-out manifests are required")
    left: dict[str, set[str]] = {}
    right: dict[str, set[str]] = {}
    missing_family = 0
    missing_fingerprint = 0
    inputs = []
    for role, paths, target in (("exposed", exposed, left), ("heldout", heldout, right)):
        for path in paths:
            rows = read_rows(path)
            inputs.append({"role": role, "path": str(path), "sha256": file_sha256(path),
                           "count": len(rows)})
            for index, row in enumerate(rows, 1):
                keys = source_keys(row)
                if not row.get("source_family_id"):
                    missing_family += 1
                if not any(k.startswith(("text:", "content:")) for k in keys):
                    missing_fingerprint += 1
                for key in keys:
                    target.setdefault(key, set()).add(f"{path}:{index}")
    collisions = [{"key": key, "exposed": sorted(left[key]), "heldout": sorted(right[key])}
                  for key in sorted(left.keys() & right.keys())]
    return {
        "schema_version": 1, "inputs": inputs, "collision_count": len(collisions),
        "collisions": collisions, "missing_family_rows": missing_family,
        "missing_fingerprint_rows": missing_fingerprint,
        "status": "HOLD" if collisions else
        "INCOMPLETE" if missing_family or missing_fingerprint else "NO_KNOWN_OVERLAP",
        "limitations": ["Only supplied manifests were checked; completeness is not verified.",
                        "No semantic paraphrase detection or independent trial-family validation."],
    }


def source_review(row: dict, *, as_of: datetime, max_age_days: int = 90) -> dict:
    """Assess supplied source review metadata, never assert an external verification."""
    if as_of.tzinfo is None or max_age_days < 1:
        raise ValueError("Require timezone-aware as_of and positive max_age_days")
    reasons = []
    if row.get("publication_status") not in {"current", "corrected"}:
        reasons.append("publication_status_not_current")
    if not isinstance(row.get("reviewed_by"), str) or not row["reviewed_by"].strip():
        reasons.append("reviewer_missing")
    if not isinstance(row.get("review_source_url"), str) or not row["review_source_url"].startswith(
        ("https://", "http://")
    ):
        reasons.append("review_source_missing")
    try:
        reviewed = datetime.fromisoformat(str(row.get("reviewed_at")).replace("Z", "+00:00"))
        if reviewed.tzinfo is None or reviewed > as_of:
            reasons.append("invalid_review_date")
        elif (as_of - reviewed).total_seconds() > max_age_days * 86400:
            reasons.append("stale_review")
    except ValueError:
        reasons.append("invalid_review_date")
    return {"id": row.get("id"), "status": "HOLD" if reasons else "METADATA_CURRENT",
            "reasons": reasons, "as_of": as_of.astimezone(timezone.utc).isoformat(),
            "external_verification_performed": False}
