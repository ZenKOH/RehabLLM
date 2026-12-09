import json
from datetime import datetime, timezone

import pytest

from rehab_minillm.integrity import (
    audit_overlap,
    check_tokenizer_binding,
    file_sha256,
    freeze_benchmark,
    source_review,
    token_manifest_binding,
    verify_benchmark,
)


def write_rows(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


def test_tokenizer_identity_and_legacy():
    a, b = "a" * 64, "b" * 64
    payload = {"tokenizer_sha256": a, "tokenizer_binding": "bound"}
    assert check_tokenizer_binding(payload, a, strict=True) == "bound"
    with pytest.raises(ValueError, match="mismatch"):
        check_tokenizer_binding(payload, b)
    with pytest.raises(ValueError, match="Legacy"):
        check_tokenizer_binding({}, a, strict=True)
    with pytest.warns(RuntimeWarning):
        assert check_tokenizer_binding({}, a) == "legacy_unverified"
    with pytest.raises(ValueError, match="ancestry"):
        check_tokenizer_binding({"tokenizer_sha256": a}, a, strict=True)


def test_token_manifest_rejects_modified_binary(tmp_path):
    train, val = tmp_path / "train.bin", tmp_path / "val.bin"
    train.write_bytes(b"a")
    val.write_bytes(b"b")
    sha = "a" * 64
    (tmp_path / "token_manifest.json").write_text(json.dumps({
        "schema_version": 1, "tokenizer_sha256": sha,
        "splits": {"train": {"sha256": file_sha256(train)},
                   "val": {"sha256": file_sha256(val)}},
    }))
    token_manifest_binding(train, val, sha)
    val.write_bytes(b"c")
    with pytest.raises(ValueError, match="binary mismatch"):
        token_manifest_binding(train, val, sha)


def test_freeze_detects_content_changes(tmp_path):
    path = write_rows(tmp_path / "bench.jsonl", [{"id": "a", "prompt": "Question"}])
    manifest = freeze_benchmark(path)
    verify_benchmark(path, manifest)
    write_rows(path, [{"id": "a", "prompt": "Changed"}])
    with pytest.raises(ValueError, match="mismatch"):
        verify_benchmark(path, manifest)


def test_overlap_family_and_normalized_text(tmp_path):
    old = write_rows(tmp_path / "old.jsonl", [
        {"id": "1", "source_family_id": "trialA", "text": "Same  text"},
    ])
    new = write_rows(tmp_path / "new.jsonl", [
        {"id": "2", "source_family_id": "trialA", "text": "same text"},
    ])
    report = audit_overlap([old], [new])
    assert report["status"] == "HOLD"
    assert report["collision_count"] == 2
    write_rows(new, [{"id": "2", "text": "different"}])
    assert audit_overlap([old], [new])["status"] == "INCOMPLETE"
    write_rows(new, [{"id": "2", "source_family_id": "trialB", "text": "different"}])
    assert audit_overlap([old], [new])["status"] == "NO_KNOWN_OVERLAP"


def test_source_review_does_not_certify_external_sources():
    row = {"id": "1", "publication_status": "current", "reviewed_by": "reviewer",
           "review_source_url": "https://example.org", "reviewed_at": "2026-12-01T00:00:00Z"}
    now = datetime(2026, 12, 9, tzinfo=timezone.utc)
    result = source_review(row, as_of=now)
    assert result["status"] == "METADATA_CURRENT"
    assert not result["external_verification_performed"]
    assert source_review(row, as_of=now, max_age_days=1)["status"] == "HOLD"
    assert source_review({**row, "publication_status": "retracted"}, as_of=now)[
        "status"
    ] == "HOLD"
