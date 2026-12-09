#!/usr/bin/env python3
"""Research-only local evidence retrieval, annotation and benchmarking."""
from __future__ import annotations

import argparse
import json
import sqlite3
from datetime import datetime
from pathlib import Path

from rehab_minillm.integrity import read_rows
from rehab_minillm.rehabevidence import adjudicate, evidence_packet, retrieval_benchmark


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    packet = sub.add_parser("packet")
    packet.add_argument("--query", required=True)
    packet.add_argument("--limit", type=int, default=10)
    review = sub.add_parser("adjudicate")
    review.add_argument("--annotations", required=True)
    bench = sub.add_parser("benchmark")
    bench.add_argument("--benchmark", required=True)
    bench.add_argument("--k", type=int, default=10)
    for command in (packet, review, bench):
        command.add_argument("--index", required=True)
        command.add_argument("--out")
    for command in (packet, review):
        command.add_argument("--as-of", required=True)
        command.add_argument("--max-age-days", type=int, default=90)
    for command in (packet, bench):
        command.add_argument("--match-mode", choices=("any", "all"), default="any")
    args = parser.parse_args()
    try:
        if args.action == "benchmark":
            result = retrieval_benchmark(
                args.index, args.benchmark, k=args.k, match_mode=args.match_mode
            )
        else:
            as_of = datetime.fromisoformat(args.as_of.replace("Z", "+00:00"))
            if args.action == "packet":
                result = evidence_packet(
                    args.index, args.query, as_of=as_of, limit=args.limit,
                    match_mode=args.match_mode, max_age_days=args.max_age_days,
                )
            else:
                result = adjudicate(
                    args.index, read_rows(args.annotations), as_of=as_of,
                    max_age_days=args.max_age_days,
                )
        rendered = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
        if args.out:
            output = Path(args.out)
            inputs = [args.index, getattr(args, "annotations", None),
                      getattr(args, "benchmark", None)]
            if output.resolve() in {Path(path).resolve() for path in inputs if path}:
                raise ValueError("Output must differ from inputs")
            output.parent.mkdir(parents=True, exist_ok=True)
            with output.open("x", encoding="utf-8") as handle:
                handle.write(rendered)
        print(rendered, end="")
    except (ValueError, TypeError, OSError, sqlite3.Error) as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    main()
