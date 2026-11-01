# Can a cheap decision model read every section for every question? (DECISIONS 2026-10-31.) Tested against the checked
# FastAPI keys, dev rows only: for each question JEV is asked about all sections, and the sections holding a known answer
# place must survive. The result is the share of known places kept at each cutoff, and how many sections Sonnet would read.
#   python -m evaluation.writer.jev_scan --questions 3
import argparse
import asyncio
import json
import os
import random
import statistics
import time
from pathlib import Path

from typesafe_sdk import AsyncTypeSafeClient, Noul

from evaluation.parse import parse
from evaluation.writer.spans import sections

ROOT = Path(__file__).resolve().parent.parent.parent
DOCS = ROOT / "evaluation" / "fastapi" / "docs"
QUESTIONS = ROOT / "evaluation" / "fastapi" / "questions.jsonl"
OUT = ROOT / "evaluation" / "fastapi" / "generated"
CUTOFFS = [0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7]
ASK = ("Does the passage answer the question, fully or in part? Yes only if a careful reader could take at least part of "
       "the answer from this passage alone.")


def corpus():
    out = []
    for p in sorted(DOCS.glob("*.md")):
        text = open(p, encoding="utf-8", newline="").read()
        for name, a, b in sections(p.name, text, parse(p.name, text)):
            out.append({"doc": name, "start": a, "end": b, "text": text[a:b]})
    return out


async def scan(client, gate, question, sec):
    async with gate:
        r = await client.system_one(state={"question": question, "passage": sec["text"]},
                                    questions={"answers": Noul(instructions=ASK)})
    return r


def holds(sec, span):
    return sec["doc"] == span["doc"] and span["start"] < sec["end"] and sec["start"] < span["end"]


async def run(args):
    rows = [json.loads(line) for line in open(QUESTIONS, encoding="utf-8")]
    rows = [r for r in rows if r["split"] == "dev" and r["gold"]]
    random.Random(42).shuffle(rows)
    rows = rows[:args.questions]
    secs = corpus()
    print(f"{len(rows)} questions x {len(secs)} sections, {args.workers} at once", flush=True)
    gate, kept, tokens, t0, errors = asyncio.Semaphore(args.workers), [], 0, time.time(), 0
    async with AsyncTypeSafeClient() as client:
        first = await scan(client, gate, rows[0]["question"], secs[0])
        if args.show:
            print(repr(first)[:900])
            return
        for r in rows:
            got = await asyncio.gather(*[scan(client, gate, r["question"], s) for s in secs], return_exceptions=True)
            probs = []
            for g in got:
                if isinstance(g, Exception):
                    errors += 1
                    probs.append(1.0)                  # a failed call is sent on, never dropped
                else:
                    probs.append(g.answers["answers"].noul)
                    tokens += (g.usage.input_tokens or 0) if g.usage else 0
            known = {i for i, s in enumerate(secs) if any(holds(s, sp) for sp in r["gold"])}
            kept.append({"id": r["id"], "known": len(known), "probs_known": [round(probs[i], 3) for i in sorted(known)],
                         "by_cutoff": {c: {"sections": sum(p >= c for p in probs),
                                           "known_kept": sum(probs[i] >= c for i in known)} for c in CUTOFFS}})
            print(r["id"], len(known), "known", kept[-1]["probs_known"][:8], flush=True)
    secs_time = time.time() - t0
    print(f"\n{'cutoff':>7}{'known kept':>12}{'sections per question':>24}")
    for c in CUTOFFS:
        k = sum(x["by_cutoff"][c]["known_kept"] for x in kept)
        n = sum(x["known"] for x in kept)
        print(f"{c:7}{k / max(n, 1):12.0%}{statistics.mean(x['by_cutoff'][c]['sections'] for x in kept):24.1f}")
    print(f"{secs_time:.0f}s, {tokens} tokens, ${tokens * 0.042 / 1e6:.3f} at $0.042 per million, {errors} failed calls")
    (OUT / "jev_scan.json").write_text(json.dumps(kept, indent=1), encoding="utf-8")


def main():
    for line in open(ROOT / ".env", encoding="utf-8"):
        if "=" in line:
            k, v = line.strip().split("=", 1)
            os.environ.setdefault(k, v)
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", type=int, default=3)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--show", action="store_true")
    asyncio.run(run(ap.parse_args()))


if __name__ == "__main__":
    main()
