"""Inspect the W/D/L target distribution before using an Oracle benchmark."""

import argparse
import json
import math
from collections import Counter, defaultdict


def audit(rows):
    ids = set()
    sources = Counter()
    buckets = defaultdict(list)
    for row in rows:
        pid = row.get("id")
        if pid in (None, "") or pid in ids:
            raise ValueError(f"Missing or duplicate Oracle id {pid!r}")
        ids.add(pid)
        wdl = row.get("oracle_wdl_stm")
        if (not isinstance(wdl, list) or len(wdl) != 3
                or not all(type(x) in (float, int) and math.isfinite(x) and 0 <= x <= 1 for x in wdl)
                or abs(sum(wdl) - 1) > 2e-6):
            raise ValueError(f"Invalid W/D/L at {pid!r}: {wdl!r}")
        buckets[row["bucket"]].append(wdl[1])
        sources[row.get("draw_diag", {}).get("source", "unknown")] += 1
    if not ids:
        raise ValueError("Empty Oracle")
    errors = []
    if not any(any(ds) for ds in buckets.values()):
        errors.append("All draw targets are zero")
    valid_sources = {"root_drawrate", "moveInfos_weighted_drawrate", "moveInfos_partial_drawrate"}
    if set(sources) - valid_sources:
        errors.append("Missing or unverified drawrate source")
    return {
        "rows": len(ids), "sources": dict(sources), "errors": errors,
        "buckets": {b: {"rows": len(ds), "nonzero_draw": sum(d > 0 for d in ds),
                        "mean_draw": sum(ds) / len(ds)} for b, ds in buckets.items()},
    }


def require_valid(rows):
    report = audit(rows)
    if report["errors"]:
        raise ValueError(f"Rebuild Oracle with verified drawrate labels: {report}")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("oracle")
    with open(parser.parse_args().oracle, encoding="utf-8") as f:
        result = audit(json.loads(line) for line in f if line.strip())
    print(json.dumps(result, indent=2))
    raise SystemExit(1 if result["errors"] else 0)
