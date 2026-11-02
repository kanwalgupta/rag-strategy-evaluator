# How well does the marking step find answer places? The checked FastAPI keys (dev only) are the yardstick: each question
# starts from one known place, as a written question would, and the step must find the others. Places it adds that the key
# lacks are listed for reading: each is either the step's error or a place the key missed, so they aren't counted as wrong.
#   python -m evaluation.writer.key_test --budget 5
import argparse
import json
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import anthropic
from typesafe_sdk import TypeSafeClient

from evaluation.writer import mark

ROOT = Path(__file__).resolve().parent.parent.parent
QUESTIONS = ROOT / "evaluation" / "fastapi" / "questions.jsonl"
OUT = ROOT / "evaluation" / "fastapi" / "generated" / "key_test.json"


def overlaps(a, b):
    return a["doc"] == b["doc"] and a["start"] < b["end"] and b["start"] < a["end"]


def pieces(r):
    groups = {}
    for i, g in enumerate(r["gold"]):
        groups.setdefault(g.get("piece", 0 if r.get("gold_mode", "any").lower() == "any" else i), []).append(g)
    return list(groups.values())


def main():
    for line in open(ROOT / ".env", encoding="utf-8"):
        if "=" in line:
            k, v = line.strip().split("=", 1)
            os.environ.setdefault(k, v)
    mark.client, mark.jev = anthropic.Anthropic(), TypeSafeClient()
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=float, required=True)
    ap.add_argument("--questions", type=int, default=100)
    a = ap.parse_args()
    corpus, secs = mark.load_corpus()
    rows = [json.loads(line) for line in open(QUESTIONS, encoding="utf-8")]
    rows = [r for r in rows if r["split"] == "dev" and r["gold"]]
    random.Random(42).shuffle(rows)
    rng, results = random.Random(42), []
    started = time.perf_counter()
    with ThreadPoolExecutor(32) as pool:
        for r in rows[:a.questions]:
            if mark.spent() >= a.budget:
                print("STOPPED at the budget")
                break
            groups = pieces(r)
            starts = [rng.choice(c) for c in groups]
            home = [s for st in starts for s in secs if s["doc"] == st["doc"] and s["start"] <= st["start"] < s["end"]]
            row = {"query": r["question"]}
            found, note = mark.find_copies(row, starts, home, secs, corpus, pool)
            known = [(g, st, fnd) for c, st, fnd in zip(groups, starts, found) for g in c if not overlaps(g, st)]
            hits = sum(any(overlaps(g, f) for f in fnd) for g, _, fnd in known)
            extra = [f for c, fnd in zip(groups, found) for f in fnd if not any(overlaps(f, g) for g in c)]
            results.append({"id": r["id"], "source": r["source"], "known_other": len(known), "found": hits, "note": note,
                            "starts": starts, "found_spans": found,
                            "extra": [{"doc": f["doc"], "text": f["text"][:200]} for f in extra], "question": r["question"]})
            print(r["id"], f"found {hits} of {len(known)}, extra {len(extra)}, ${mark.spent():.2f}", flush=True)
            OUT.write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")
    OUT.write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")
    for name, sel in (("all", results), ("hand-written", [x for x in results if x["source"] == "hand-written"]),
                      ("llm-written", [x for x in results if x["source"] != "hand-written"])):
        known = sum(x["known_other"] for x in sel)
        print(f"{name}: {len(sel)} questions, other known places found {sum(x['found'] for x in sel)} of {known}"
              f" ({sum(x['found'] for x in sel) / max(known, 1):.0%}); places added beyond the key {sum(len(x['extra']) for x in sel)}")
    print(f"cost ${mark.spent():.2f}, {time.perf_counter() - started:.0f}s; jev scan {mark.times['jev scan']:.0f}s; failures {dict(mark.failures)}")


if __name__ == "__main__":
    main()
