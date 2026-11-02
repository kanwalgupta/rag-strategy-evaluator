# Where should the score bands sit? (Kanwal's three-band design, DECISIONS 2026-11-01.) JEV scores every section for every dev
# question, with three replies: full, part, none. All scores are saved, so later analysis costs nothing. Then Sonnet reads a
# sample of high-scoring sections the key doesn't list, to learn how often a high score is right.
#   python -m evaluation.writer.jev_bands scan --questions 2
#   python -m evaluation.writer.jev_bands sample --size 40 --budget 1
import argparse
import asyncio
import json
import os
import random
import time
from pathlib import Path

import anthropic
from pydantic import BaseModel
from typesafe_sdk import AsyncTypeSafeClient, Choice

ROOT = Path(__file__).resolve().parent.parent.parent
QUESTIONS = ROOT / "evaluation" / "fastapi" / "questions.jsonl"
OUT = ROOT / "evaluation" / "fastapi" / "generated" / "jev_scores.json"
AT_ONCE = 16
CUTOFFS = [0.1, 0.2, 0.3, 0.5, 0.7, 0.8, 0.9]
ASK = Choice(instructions="Would this passage help answer the question? Different wording counts. Code counts. Read only what the passage says.",
             criteria={"full": "The passage alone answers the whole question.",
                       "part": "The passage gives a real part of the answer: one needed fact, step or item, in any wording.",
                       "none": "The passage gives no part of the answer, even if it is on a related topic."})


class Verdict(BaseModel):
    yes: bool
    quote: str


def env():
    for line in open(ROOT / ".env", encoding="utf-8"):
        if "=" in line:
            k, v = line.strip().split("=", 1)
            os.environ.setdefault(k, v)


def dev_rows():
    rows = [json.loads(line) for line in open(QUESTIONS, encoding="utf-8")]
    rows = [r for r in rows if r["split"] == "dev" and r["gold"]]
    random.Random(42).shuffle(rows)
    return rows


async def scan_one(client, gate, question, secs, tally):
    async def one(sec):
        async with gate:
            try:
                r = await client.system_one(state={"question": question, "passage": sec["text"]}, questions={"helps": ASK})
                tally["tokens"] += (r.usage.input_tokens or 0) if r.usage else 0
                p = r.answers["helps"].probabilities
                return round(p.get("full", 0) + p.get("part", 0), 3)
            except Exception as e:
                tally["failed"] += 1
                tally["why"] = type(e).__name__
                return None
    return await asyncio.gather(*[one(s) for s in secs])


def holds(sec, g):
    return sec["doc"] == g["doc"] and g["start"] < sec["end"] and sec["start"] < g["end"]


async def scan(args):
    from evaluation.writer.mark import load_corpus
    _, secs = load_corpus()
    rows = dev_rows()[:args.questions]
    gate, tally, t0, out = asyncio.Semaphore(AT_ONCE), {"tokens": 0, "failed": 0}, time.time(), {}
    async with AsyncTypeSafeClient() as client:
        for r in rows:
            out[r["id"]] = await scan_one(client, gate, r["question"], secs, tally)
    OUT.write_text(json.dumps(out), encoding="utf-8")
    print(f"{time.time() - t0:.0f}s, {tally['tokens']} tokens, ${tally['tokens'] * 0.042 / 1e6:.2f}, failed {tally['failed']} {tally.get('why', '')}")
    report(rows, secs, out)


def report(rows, secs, out):
    print(f"{'cutoff':>7}{'known kept':>12}{'yours':>8}{'llm':>7}{'median pages':>14}{'worst':>7}")
    for c in CUTOFFS:
        cells = {"all": [0, 0], "hand-written": [0, 0], "llm-written": [0, 0]}
        pages = []
        for r in rows:
            scores = out[r["id"]]
            kept = [i for i, s in enumerate(scores) if s is None or s >= c]
            pages.append(len(kept))
            known = [i for i, s in enumerate(secs) if any(holds(s, g) for g in r["gold"])]
            for name in ("all", r["source"]):
                cells[name][0] += sum(i in kept for i in known)
                cells[name][1] += len(known)
        pct = {k: v[0] / max(v[1], 1) for k, v in cells.items()}
        pages.sort()
        print(f"{c:7}{pct['all']:12.0%}{pct['hand-written']:8.0%}{pct['llm-written']:7.0%}{pages[len(pages) // 2]:14}{pages[-1]:7}")


def sample(args):
    from evaluation.writer.mark import load_corpus
    _, secs = load_corpus()
    client = anthropic.Anthropic()
    out = json.loads(OUT.read_text(encoding="utf-8"))
    rows = {r["id"]: r for r in dev_rows()}
    rng = random.Random(42)
    for low, high in ((0.3, 0.5), (0.5, 0.7), (0.7, 0.9), (0.9, 1.01)):
        pool = [(rid, i) for rid, scores in out.items() for i, s in enumerate(scores)
                if s is not None and low <= s < high and not any(holds(secs[i], g) for g in rows[rid]["gold"])]
        rng.shuffle(pool)
        right, cost = 0, 0.0
        for rid, i in pool[:args.size]:
            r = client.messages.parse(model="claude-sonnet-5-5", max_tokens=2000, output_format=Verdict, output_config={"effort": "medium"},
                                      system="You judge as a careful developer who reads code but doesn't know the answers. Use only the passage.",
                                      messages=[{"role": "user", "content": f"Question: {rows[rid]['question']}\n\nPassage:\n{secs[i]['text']}\n\n"
                                                 "Does this passage answer the question, or give a real part of the answer, in any wording? Quote it if yes."}])
            cost += r.usage.input_tokens * 2 / 1e6 + r.usage.output_tokens * 10 / 1e6
            right += bool(r.parsed_output and r.parsed_output.yes and r.parsed_output.quote in secs[i]["text"])
        print(f"score {low}-{high}: {len(pool)} sections not in the key; of {min(args.size, len(pool))} read, Sonnet says {right} really help (${cost:.2f})", flush=True)


def main():
    env()
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("scan")
    s.add_argument("--questions", type=int, default=100)
    t = sub.add_parser("sample")
    t.add_argument("--size", type=int, default=30)
    a = ap.parse_args()
    if a.cmd == "scan":
        asyncio.run(scan(a))
    else:
        sample(a)


if __name__ == "__main__":
    main()
