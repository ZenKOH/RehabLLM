#!/usr/bin/env python3
"""CPU-only benchmark freezing, exposure audit and source-review preflight."""
import argparse
import json
from datetime import datetime
from pathlib import Path

from rehab_minillm.integrity import (
    audit_overlap,
    environment_snapshot,
    freeze_benchmark,
    read_rows,
    source_review,
    verify_benchmark,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    freeze = sub.add_parser("freeze")
    freeze.add_argument("--benchmark", required=True)
    freeze.add_argument("--manifest", required=True)
    verify = sub.add_parser("verify")
    verify.add_argument("--benchmark", required=True)
    verify.add_argument("--manifest", required=True)
    audit = sub.add_parser("overlap")
    audit.add_argument("--exposed", nargs="+", required=True)
    audit.add_argument("--heldout", nargs="+", required=True)
    review = sub.add_parser("sources")
    review.add_argument("--input", required=True)
    review.add_argument("--as-of", required=True)
    review.add_argument("--max-age-days", type=int, default=90)
    sub.add_parser("environment")
    args = parser.parse_args()
    status = 0
    if args.action == "freeze":
        result = freeze_benchmark(args.benchmark)
        with Path(args.manifest).open("x", encoding="utf-8") as handle:
            json.dump(result, handle, indent=2)
            handle.write("\n")
    elif args.action == "verify":
        verify_benchmark(args.benchmark, json.loads(Path(args.manifest).read_text()))
        result = {"status": "HASH_MATCH", "independence_verified": False}
    elif args.action == "overlap":
        result = audit_overlap(args.exposed, args.heldout)
        status = 0 if result["status"] == "NO_KNOWN_OVERLAP" else 2
    elif args.action == "sources":
        rows = read_rows(args.input)
        as_of = datetime.fromisoformat(args.as_of.replace("Z", "+00:00"))
        results = [source_review(row, as_of=as_of, max_age_days=args.max_age_days)
                   for row in rows]
        result = {"results": results, "external_verification_performed": False}
        status = 2 if any(r["status"] == "HOLD" for r in results) else 0
    else:
        result = environment_snapshot()
    print(json.dumps(result, indent=2, sort_keys=True))
    return status


if __name__ == "__main__":
    raise SystemExit(main())
