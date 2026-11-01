# Mark and check stages of the question writer (docs/QUESTION_PLAN.md; DECISIONS 2026-10-31 and 2026-11-01). JEV reads every
# section for each question and passes the likely ones on; Claude Sonnet 5.5 judges those, with a quote; Python checks each
# quote is in the file. A row that can't be proved is rejected and counted; nothing is repaired by hand.
#   python -m evaluation.writer.mark --keep 3      mark written.jsonl, keep up to 3 rows per recipe
import argparse
import json
import os
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import anthropic
from pydantic import BaseModel
from typesafe_sdk import Choice, Noul, TypeSafeClient

from evaluation import check_questions
from evaluation.parse import parse
from evaluation.splits import assign_splits
from evaluation.writer.recipes import RECIPES
from evaluation.writer.spans import clean_span, exact_copies, locate, says_silent, sections, writer_voice

ROOT = Path(__file__).resolve().parent.parent.parent
DOCS = ROOT / "evaluation" / "fastapi" / "docs"
WORK = ROOT / "evaluation" / "fastapi" / "generated"
JUDGE = "claude-sonnet-5-5"
CUTOFF = 0.3                                          # JEV score a section needs to reach Sonnet
MAX_PAGES = 40                                        # at most this many sections per question reach Sonnet
MAX_QUOTE = 300                                       # a writer's quote longer than this goes back to be shortened
WORDING_KINDS = {"how-to", "yes/no", "why", "comparison", "fact"}   # kinds JEV can read from the wording (65 of 75 on dev)
READER_STANDARD = """You judge as a smart, careful reader with the general background the documents expect of their audience (here, a developer who reads code). You have that field's vocabulary but not its answers: you never fill a gap from experience. Anything subject-specific must come from the text. Every yes rests on an exact quote; no quote means no."""
ASK = ("Does the passage answer the question, fully or in part? Yes only if a careful reader could take at least part of "
       "the answer from this passage alone.")
KIND = Choice(instructions="What kind of question is this? Judge how it asks, not the topic.", criteria={
    "how-to": "Asks how to do or set up something.",
    "yes/no": "Can be answered yes or no; starts like is, can, does, do, should.",
    "why": "Asks for the reason something is so.",
    "fact": "Asks for one specific fact, definition, name or value.",
    "exact term": "Hinges on one exact code name, option or identifier.",
    "list": "Asks for all the items, features or ways of something.",
    "comparison": "Asks how two things differ, or which is better.",
    "chained": "Needs one step's result to answer the next, a link across facts."})

usage = Counter()
times = Counter()
client, jev = None, None


def timed(stage):
    """Add a stage's seconds to the run's time record (Kanwal, 2026-11-01: time is recorded for every stage)."""
    def wrap(f):
        def run(*a, **k):
            t0 = time.perf_counter()
            try:
                return f(*a, **k)
            finally:
                times[stage] += time.perf_counter() - t0
        return run
    return wrap


def ask(system, user, schema):
    """One Sonnet judgment. Returns a parsed object, or None if the model declined or the reply didn't fit."""
    r = client.messages.parse(model=JUDGE, max_tokens=4000, system=system, messages=[{"role": "user", "content": user}],
                              output_format=schema, output_config={"effort": "medium"})
    usage["calls"] += 1
    usage["in"] += r.usage.input_tokens
    usage["out"] += r.usage.output_tokens
    return None if r.stop_reason == "refusal" else r.parsed_output


class Solved(BaseModel):
    answer: str
    parts: list[str]
    missing: str


class Verdict(BaseModel):
    yes: bool
    quote: str


class Stated(BaseModel):
    piece: int
    quote: str


class Copies(BaseModel):
    stated: list[Stated]


class Answer(BaseModel):
    expected_answer: str


class Reader(BaseModel):
    verdict: str
    reason: str


def load_corpus():
    corpus, secs = {}, []
    for p in sorted(DOCS.glob("*.md")):
        text = open(p, encoding="utf-8", newline="").read()
        corpus[p.name] = text
        secs += [{"doc": n, "start": a, "end": b, "text": text[a:b]} for n, a, b in sections(p.name, text, parse(p.name, text))]
    return corpus, secs


@timed("jev scan")
def jev_pages(question, secs, pool, skip=()):
    """Read every section for this question. Returns the likely ones, best first, and how many passed before the limit.
    A failed call is passed on, never dropped."""
    def score(sec):
        try:
            r = jev.system_one(state={"question": question, "passage": sec["text"]}, questions={"answers": Noul(instructions=ASK)})
            usage["jev_calls"] += 1
            usage["jev_in"] += (r.usage.input_tokens or 0) if r.usage else 0
            return r.answers["answers"].noul
        except Exception:
            usage["jev_failed"] += 1
            return 1.0
    todo = [s for s in secs if (s["doc"], s["start"]) not in skip]
    scored = sorted(zip(pool.map(score, todo), range(len(todo))), key=lambda x: -x[0])
    passed = [todo[i] for p, i in scored if p >= CUTOFF]
    return passed[:MAX_PAGES], len(passed)


def kind_of(question):
    return jev.system_one(state={"question": question}, questions={"kind": KIND}).answers["kind"].choice


def span_at(sec, quote, corpus):
    pos = locate(quote, corpus[sec["doc"]], sec["start"], sec["end"])
    if not pos:
        return None
    a, b = clean_span(corpus[sec["doc"]], *pos)
    return {"doc": sec["doc"], "start": a, "end": b, "text": corpus[sec["doc"]][a:b]} if a < b else None


def solve(row, used):
    """The answer and its marked parts, written from the whole sections, so nothing beside a quote is missed (finding: qw-003)."""
    text = "\n\n---\n\n".join(s["text"] for s in used)
    return ask(READER_STANDARD + "\nWrite plainly and directly. Never say 'the text', 'the passage' or 'according to'.",
               f"Question: {row['query']}\n\nPassages:\n{text}\n\nanswer: the ideal short answer, from these passages only. "
               "parts: for each separate fact the answer needs, the shortest exact text copied character for character. "
               "Every part of the question needs its own text. Leave out anything the answer doesn't need, such as status messages. "
               "Each entry must be understandable alone: if it says 'they' or 'it', widen it to what that refers to. A list's lead-in "
               "joins the first item. missing: any part of the question these passages do not answer; empty if none.", Solved)


@timed("find copies, including its scan")
def find_copies(row, spans, used, secs, corpus, pool):
    """Other places stating the same pieces. JEV narrows all sections down; Sonnet judges each, one call per section."""
    home = {(s["doc"], s["start"]) for s in used}
    pages, passed = jev_pages(row["query"], secs, pool, skip=home)
    numbered = "\n".join(f"{i}. {s['text']}" for i, s in enumerate(spans, 1))

    def judge(sec):
        r = ask(READER_STANDARD, f"Question: {row['query']}\n\nFacts needed:\n{numbered}\n\nPassage ({sec['doc']}):\n{sec['text']}\n\n"
                "Which numbered facts does this passage alone state, completely, so a reader needs nothing else? Copies must state "
                "the same fact, not a related one. For each, give its number and the shortest exact quote. If none, return an empty list.",
                Copies)
        return sec, r.stated if r else []
    found, bad = [[] for _ in spans], 0
    for sec, stated in pool.map(judge, pages):
        for s in stated:
            span = span_at(sec, s.quote, corpus)
            if span and 1 <= s.piece <= len(spans):
                found[s.piece - 1].append(span)
            else:
                bad += 1
    return found, f"JEV passed {passed} of {len(secs)} sections, {len(pages)} judged, {sum(map(len, found))} copies, {bad} bad quotes"


@timed("proof of absence, including its scan")
def absent(what, row, secs, pool, prompt):
    """Proof of absence: every section read by JEV, the likely ones judged. Any yes with a real quote fails."""
    words = sorted({w.lower() for t_ in (row.get("search_terms") or []) for w in t_.split() if len(w) > 2})
    if not words:
        return False, "no search words"
    pages, passed = jev_pages(what, secs, pool)

    def check(sec):
        r = ask(READER_STANDARD, f"{prompt}: {what}\n\nPassage ({sec['doc']}):\n{sec['text']}\n\nQuote the exact words if yes. If not, answer no.", Verdict)
        return bool(r and r.yes and r.quote and r.quote in sec["text"])
    hits = sum(pool.map(check, pages))
    counts = {w: sum(w in s["text"].lower() for s in secs) for w in words[:12]}
    return not hits, f"Search terms and sections matched: {counts}. JEV passed {passed} of {len(secs)} sections, {len(pages)} judged, {hits} answered it."


def alone_answers(row, used):
    """Two-piece rows: if one section answers the whole question, it isn't really two pieces."""
    for sec in used:
        r = ask(READER_STANDARD, f"Question: {row['query']}\n\nPassage:\n{sec['text']}\n\nDoes this passage alone answer the whole question? Quote if yes.", Verdict)
        if r and r.yes:
            return True
    return False


def expected(row, spans, how="Write the ideal short answer. Claim only what the text states."):
    text = "\n---\n".join(g["text"] for g in spans)
    r = ask(READER_STANDARD + "\nWrite plainly. Never say 'the text' or 'according to'.", f"Question: {row['query']}\n\nText:\n{text}\n\n{how}", Answer)
    return r.expected_answer if r else ""


def reader_check(question, answer, spans):
    text = "\n---\n".join(g["text"] for g in spans) or "(no text)"
    r = ask(READER_STANDARD, f"Question: {question}\nExpected answer: {answer}\n\nText:\n{text}\n\nUsing only this text, is the expected "
            "answer TRUE, FALSE or NOT GIVEN? verdict is one of those. Give the quote behind a TRUE in reason.", Reader)
    return (r.verdict.strip().upper(), r.reason) if r else ("NOT GIVEN", "")


def unanswerable_row(row, recipe, used, secs, corpus, pool, base):
    spans = [s for q in row["quote"].split("||") for s in [next((x for x in (span_at(u, q, corpus) for u in used) if x), None)] if s]
    base["evidence"] = spans
    if recipe.outcome == "false-premise":
        if not spans:
            return None, "evidence quote not in the file"
        r = ask(READER_STANDARD, f"Question: {row['query']}\n\nText:\n" + "\n---\n".join(s["text"] for s in spans) +
                "\n\nDoes this text contradict something the question assumes? Quote the contradicting words.", Verdict)
        if not (r and r.yes):
            return None, "evidence does not contradict the question"
        answer = expected(row, spans, "The question assumes something wrong. Correct it using only this text, in one or two sentences.")
        verdict, why = reader_check(row["query"], answer, spans)
        if verdict != "TRUE":
            return None, f"reader check {verdict}: {why[:80]}"
        ok, note = absent(row["query"], row, secs, pool, "Does this passage support what this question assumes")
        if not ok:
            return None, "another section supports the assumption"
    else:
        answer = row["answer"]
        ok, note = absent(row["query"], row, secs, pool, "Does this passage answer this, fully or in part")
        if not ok:
            return None, "proof of absence failed: answered somewhere"
    return {**base, "type": "unanswerable", "gold": [], "reference_answer": "NOT IN CORPUS", "expected_answer": answer, "note": note}, "kept"


def trap_proof(row, recipe, used, by_doc):
    """A trap tag must show its trap. Returns (ok, note text)."""
    tag = recipe.tags[0] if recipe.tags else ""
    if tag not in ("exclusion", "chronology"):
        return True, ""
    quote = (row.get("trap_quote") or "").strip()
    if not quote or not any(quote in s["text"] for s in used):
        return False, ""
    if tag == "exclusion":
        excluded = (row.get("excluded") or "").strip()
        ok = bool(excluded) and excluded.lower() in row["query"].lower()
        return ok, f"Excluded: {excluded}. Trap passage: {quote[:160]}"
    if recipe.pair:
        return True, f"Depends on: {quote[:160]}"
    r = ask(READER_STANDARD, f"Text: {quote}\n\nDoes this state that an old way was replaced or deprecated by a new one? Quote it if yes.", Verdict)
    return bool(r and r.yes), f"Change stated: {quote[:160]}"


def real_link(row, used):
    """Two sections must share a real subject: one quote from each, each found in its section."""
    quotes = row.get("link_quotes") or []
    return len(quotes) >= 2 and all(any(q.strip() and q.strip() in s["text"] for q in quotes) for s in used)


def build_row(row, recipe, secs, corpus, pool):
    """One written row to one checked row, or (None, reason). Free checks first, then the paid ones."""
    if row.get("failed"):
        return None, "writer failed"
    if row.get("skip") or not row.get("query"):
        return None, "writer skipped"
    by_text = {s["text"]: s for s in secs}
    used = [by_text.get(c) for c in row["contexts"]]
    if not all(used):
        return None, "section not matched"
    kind = recipe.kind
    if recipe.name == "exact term":
        if row.get("term", "").lower() not in row["query"].lower():
            return None, "exact term: the name is not in the question"
    elif recipe.kind in WORDING_KINDS:
        said = kind_of(row["query"])
        if recipe.tags or recipe.outcome != "answer":
            kind = said if said in WORDING_KINDS else kind      # a trap sits on whatever kind the question really is
        elif said != recipe.kind:
            return None, f"kind check: asked for {recipe.kind}, JEV read {said}"
    base = {"question": row["query"], "source": "ragas-written", "kind": kind, "tags": list(recipe.tags), "evidence": []}
    proved, trap_note = trap_proof(row, recipe, used, corpus)
    if not proved:
        return None, "trap not shown"
    if recipe.outcome in ("unanswerable", "false-premise"):
        if writer_voice(row["answer"]):
            return None, "writer voice in the answer"
        return unanswerable_row(row, recipe, used, secs, corpus, pool, base)
    two = recipe.pair and recipe.name != "exclusion-elsewhere"
    if two and recipe.name != "conflicting":
        if not real_link(row, used):
            return None, "not really two pieces: no shared subject shown"
        if alone_answers(row, used):
            return None, "not really two pieces: one section answers it"
    home = used[-1:] if recipe.name == "exclusion-elsewhere" else used
    solved = solve(row, home)
    if not solved or not solved.parts:
        return None, "no answer text in the file"
    if solved.missing.strip() and recipe.outcome == "answer":
        return None, f"part of the question unanswered: {solved.missing[:70]}"
    spans, seen = [], set()
    for quote in solved.parts:
        hit = next((s for s in (span_at(sec, quote, corpus) for sec in home) if s), None)
        if not hit:
            return None, "marked text not in the file"
        if hit["text"] not in seen:
            seen.add(hit["text"])
            spans.append(hit)
    if two and len({s["doc"] for s in spans}) < 2:
        return None, "not really two pieces: quotes from one place"
    notes = [trap_note] if trap_note else []
    if recipe.outcome == "partly":
        ok, note = absent(row.get("absent_part") or row["query"], row, secs, pool, "Does this passage answer this, fully or in part")
        if not ok:
            return None, "proof of absence failed: second part is answered"
        notes.append(f"Not in the documents: {row.get('absent_part')} {note}")
        answer = row["answer"]
    else:
        answer = solved.answer
        if says_silent(answer):
            return None, "says the documents are silent, without proof"
    if writer_voice(answer):
        return None, "writer voice in the answer"
    verdict, why = reader_check(row["query"], answer, spans)
    if verdict == "FALSE" or (verdict != "TRUE" and recipe.outcome == "answer"):
        return None, f"reader check {verdict}: {why[:80]}"
    copies, note = find_copies(row, spans, home, secs, corpus, pool)
    notes.append(note)
    many = len(spans) > 1
    gold = [{**g, "piece": i} if many else g for i, (s, extra) in enumerate(zip(spans, copies), 1)
            for g in [s] + extra + exact_copies(s["text"], corpus)]
    gold = dedupe(gold)
    if many and len({g["piece"] for g in gold}) < 2:
        return None, "pieces collapsed into one"
    out = {**base, "type": "lookup", "gold": gold, "reference_answer": gold[0]["text"], "expected_answer": answer, "note": "; ".join(notes)}
    if len(gold) > 1:
        out["gold_mode"] = "all" if many else "any"
    return out, "kept"


def dedupe(gold):
    """Spans that overlap keep the longest: a checker rule."""
    out = []
    for g in sorted(gold, key=lambda x: (x["doc"], x["start"], -x["end"])):
        if out and out[-1]["doc"] == g["doc"] and g["start"] < out[-1]["end"]:
            continue
        out.append(g)
    return out


def review_page(rows, log, path):
    """What Kanwal reads: every kept row, and why the others were rejected."""
    lines = ["# Gate 1 review", "", f"{len(rows)} kept of {len(log)}. Read each: is it a good question, and is the answer right?", ""]
    for r in rows:
        lines += [f"## {r['id']}: {r['kind']}{' + ' + ', '.join(r['tags']) if r['tags'] else ''}", "", f"**Question:** {r['question']}", "",
                  f"**Answer:** {r['expected_answer']}", ""]
        if r["gold"]:
            lines += [f"**Marked places ({len(r['gold'])}, {r.get('gold_mode', 'one place')}):**", ""]
            lines += [f"- `{g['doc']}`{' piece ' + str(g['piece']) if 'piece' in g else ''}: {g['text'][:160]!r}" for g in r["gold"]]
        else:
            lines += ["**No answer in the documents.**", ""]
            lines += [f"- evidence `{e['doc']}`: {e['text'][:160]!r}" for e in r["evidence"]]
        lines += ["", f"Note: {r['note'][:240]}", ""]
    lines += ["## Rejected", ""] + [f"- {x['recipe']}: {x['outcome']}. {x['question'][:110]}" for x in log if x["outcome"] != "kept"]
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    global client, jev
    started = time.perf_counter()
    for line in open(ROOT / ".env", encoding="utf-8"):
        if "=" in line:
            k, v = line.strip().split("=", 1)
            os.environ.setdefault(k, v)
    client, jev = anthropic.Anthropic(), TypeSafeClient()
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", type=int, default=3)
    ap.add_argument("--in", dest="infile", default="written.jsonl")
    ap.add_argument("--out", default="gate1.jsonl")
    a = ap.parse_args()
    rows = [json.loads(line) for line in open(WORK / a.infile, encoding="utf-8")]
    corpus, secs = load_corpus()
    kept, log = [], []
    with ThreadPoolExecutor(16) as pool:
        for recipe in RECIPES:
            n = 0
            for row in [r for r in rows if r["recipe"] == recipe.name]:
                if n >= a.keep:
                    break
                try:
                    built, why = build_row(row, recipe, secs, corpus, pool)
                except anthropic.APIError as e:
                    built, why = None, f"API error {type(e).__name__}"
                log.append({"recipe": recipe.name, "outcome": why, "question": row.get("query") or ""})
                print(f"{recipe.name:20} {why[:58]:58} {str(row.get('query'))[:58]}", flush=True)
                if built:
                    n += 1
                    kept.append(built)
    ids = [{"id": f"qw-{i:03d}", **r} for i, r in enumerate(kept, 1)]
    split = assign_splits([(r["id"], r["type"]) for r in ids])
    ids = [{**r, "split": split[r["id"]]} for r in ids]
    path = WORK / a.out
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in ids), encoding="utf-8")
    (WORK / "mark_log.json").write_text(json.dumps(log, indent=1, ensure_ascii=False), encoding="utf-8")
    review_page(ids, log, ROOT / "docs" / "GATE1_REVIEW.md")
    print(Counter(re.sub(r":.*", "", x["outcome"]) for x in log))
    (WORK / "run_log.json").write_text(json.dumps({"seconds_by_stage": {k: round(v, 1) for k, v in times.items()},
                                                   "seconds_total": round(time.perf_counter() - started, 1), "usage": usage,
                                                   "kept": len(ids), "processed": len(log)}, indent=1), encoding="utf-8")
    print({k: round(v) for k, v in times.items()}, f"total {time.perf_counter() - started:.0f}s")
    print(dict(usage), f"Sonnet ${usage['in'] * 2 / 1e6 + usage['out'] * 10 / 1e6:.2f}, JEV ${usage['jev_in'] * 0.042 / 1e6:.2f}")
    check_questions.FILES = {str(path.relative_to(ROOT)).replace(os.sep, "/"): ("qw-", "fastapi")}
    check_questions.main()


if __name__ == "__main__":
    main()
