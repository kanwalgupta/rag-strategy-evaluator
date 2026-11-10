# CI's number check: the small SQuAD run must reproduce known scores, so a grading bug that changes every number fails
# the build instead of passing silently. BM25 only: it has no model, so its scores are the same on every machine.
import csv
import sys
from pathlib import Path

EXPECTED = {"budget": 26 / 28, "mrr": 0.8813}         # SQuAD dev, 500-token chunks, BM25 (results/2026-11-09_000430_dev)

latest = max(Path("results").glob("*_dev"), key=lambda p: p.stat().st_mtime)
row = next(r for r in csv.DictReader(open(latest / "summary.csv", encoding="utf-8"))
           if r["corpus"] == "squad" and r["chunking"] == "size-500" and r["slice"] == "group = SQuAD" and r["method"] == "BM25")
wrong = {k: (float(row[k]), v) for k, v in EXPECTED.items() if abs(float(row[k]) - v) > 0.001}
if wrong:
    sys.exit(f"SQuAD BM25 scores changed (got, expected): {wrong}")
print(f"SQuAD BM25 scores as expected: {EXPECTED}")
