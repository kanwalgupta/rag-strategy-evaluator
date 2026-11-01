# Does JEV understand answer types? (Kanwal, 2026-11-01.) We hand it the exact sections we know matter for a checked question
# and ask whether they answer it fully, partly or not at all. Every case has a known right reply. Dev rows only.
#   python -m evaluation.writer.jev_sufficient
import asyncio
import json
import os
import random
from collections import Counter
from pathlib import Path

from typesafe_sdk import AsyncTypeSafeClient, Choice

from evaluation.parse import parse
from evaluation.writer.spans import sections

ROOT = Path(__file__).resolve().parent.parent.parent
DOCS = ROOT / "evaluation" / "fastapi" / "docs"
QUESTIONS = ROOT / "evaluation" / "fastapi" / "questions.jsonl"
OUT = ROOT / "evaluation" / "fastapi" / "generated" / "jev_sufficient.json"
ASK = Choice(instructions="Using only the passages, how much of the question do they answer? Read code as text. Do not use "
                          "outside knowledge. A related topic is not an answer.",
             criteria={"full": "Every part of the question is answered by the passages, taken together.",
                       "partial": "Some of what is asked is answered, and some is missing from the passages.",
                       "none": "The passages do not answer the question, even if they are on a related topic, or they "
                               "show its assumption is wrong."})


def section_texts():
    out = []
    for p in sorted(DOCS.glob("*.md")):
        text = open(p, encoding="utf-8", newline="").read()
        out += [(name, a, b, text[a:b]) for name, a, b in sections(p.name, text, parse(p.name, text))]
    return out


def around(span, secs):
    return next(s[3] for s in secs if s[0] == span["doc"] and s[1] <= span["start"] < s[2])


def cases(rows, secs):
    """(id, group, kind, tags, passages, right reply) for every test built from a checked row."""
    rng = random.Random(42)
    for r in rows:
        tags = r.get("tags") or []
        base = (r["id"], r["question"])
        if r["gold"]:
            groups = {}
            for i, g in enumerate(r["gold"]):
                key = g.get("piece", 0 if r.get("gold_mode", "any").lower() == "any" else i)
                groups.setdefault(key, []).append(g)
            parts = [around(rng.choice(c), secs) for c in groups.values()]
            parts = list(dict.fromkeys(parts))
            shape = "several pieces" if len(groups) > 1 else "one place"
            if "partly-answerable" in tags:
                yield (*base, "partly answerable: all marked text", parts, "partial")
                continue
            yield (*base, f"all needed text: {shape}", parts, "full")
            if len(parts) > 1:
                yield (*base, "one piece removed", parts[:-1], "partial")
            for t in tags:
                yield (*base, f"trap {t}: all needed text", parts, "full")
        elif r.get("evidence"):
            label = "false premise: contradicting text" if "false-premise" in tags else "unanswerable: decoy text"
            yield (*base, label, [around(e, secs) for e in r["evidence"]][:3], "none")


async def run():
    rows = [json.loads(line) for line in open(QUESTIONS, encoding="utf-8")]
    rows = [r for r in rows if r["split"] == "dev"]
    secs = section_texts()
    todo = list(cases(rows, secs))
    print(len(todo), "cases", flush=True)
    gate, tokens = asyncio.Semaphore(8), 0

    async def one(client, c):
        nonlocal tokens
        async with gate:
            a = await client.system_one(state={"question": c[1], "passages": c[3]}, questions={"answered": ASK})
        tokens += (a.usage.input_tokens or 0) if a.usage else 0
        return a.answers["answered"].choice

    async with AsyncTypeSafeClient() as client:
        got = await asyncio.gather(*[one(client, c) for c in todo], return_exceptions=True)
    table, out = {}, []
    for c, g in zip(todo, got):
        said = "error" if isinstance(g, Exception) else g
        table.setdefault(c[2], Counter())[said] += 1
        out.append({"id": c[0], "case": c[2], "right": c[4], "said": said})
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    right = {c[2]: c[4] for c in todo}
    print(f"{'case':46}{'right reply':>12}{'correct':>10}   replies")
    for name, n in sorted(table.items()):
        total = sum(n.values())
        print(f"{name:46}{right[name]:>12}{n[right[name]]:5} of {total:<3}  {dict(n)}")
    print(f"{tokens} tokens, ${tokens * 0.042 / 1e6:.3f}")


def main():
    for line in open(ROOT / ".env", encoding="utf-8"):
        if "=" in line:
            k, v = line.strip().split("=", 1)
            os.environ.setdefault(k, v)
    asyncio.run(run())


if __name__ == "__main__":
    main()
