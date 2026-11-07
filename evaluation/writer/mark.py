# Mark and check stages of the question writer (docs/QUESTION_PLAN.md; DECISIONS 2026-10-31 and 2026-11-01). JEV reads every
# section for each question and passes the likely ones on; Claude Sonnet 5.5 judges those, with a quote; Python checks each
# quote is in the file. A row that can't be proved is rejected and counted; nothing is repaired by hand.
#   python -m evaluation.writer.mark --keep 3      mark written.jsonl, keep up to 3 rows per recipe
import argparse
import asyncio
import json
import os
import re
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import anthropic
from pydantic import BaseModel
from typesafe_sdk import AsyncTypeSafeClient, Choice, Noul, TypeSafeClient

from evaluation import check_questions
from evaluation.parse import READABLE, parse
from evaluation.splits import assign_splits
from evaluation.writer import trace
from evaluation.writer.recipes import MIX, RECIPES, TEST_LINKS
from evaluation.writer.settings import AUDIENCE, CORPUS, DOCS, LENGTHS, MAX_PARAPHRASE, READER, ROOT, WORK
from evaluation.writer.spans import (OUTDATED, clean_span, exact_copies, heading_trail, in_prose, key_terms, leans_back, locate,
                                     says_silent, sections, shared_words, spread_out, writer_voice)

JUDGE = "claude-sonnet-5-5"
SMALL = "claude-sonnet-5-5"                           # reads sections JEV is sure of; Haiku accepted weak sentences (a setting, to retest)
DROP_BELOW = 0.7                                      # sections JEV scores lower are dropped (dev: 93% of known sections kept)
KEEP_FROM = 0.9                                       # sections JEV scores higher are kept without a Sonnet decision
CUTOFF = 0.3                                          # JEV score a section needs to reach Sonnet
MIN_PAGES = 3                                         # Sonnet always reads at least the best few, so absence is never JEV's word alone
MAX_PAGES = 40                                        # at most this many sections per question reach Sonnet
JEV_AT_ONCE = 32                                      # JEV calls in flight per question
ROWS_AT_ONCE = 8                                      # questions marked at the same time, per question type
RECIPES_AT_ONCE = 5                                   # question types marked at the same time (speed, DECISIONS 2026-11-03)
JEV_SCANS_AT_ONCE = 6                                 # full-corpus JEV scans in flight across all questions
MAX_COPIES = 15                                        # places kept per piece; repeated code otherwise marks dozens
CHECKS_VERSION = "17"                                  # raise when the marking logic changes; saved results of older versions are ignored
GATHER_FILES = 2                                      # a scattered answer's pieces come from at least this many files
SPREAD_LINKS = {"gather"} | TEST_LINKS                 # rows meant to need pieces from different files
MAX_EXTRA = 9                                         # further items an answer may gain from the scan; more means it can't be marked whole
                                                      # (Kanwal's spread-out keys hold up to 10 pieces)
MIN_EXACT = 30                                        # shorter text repeats by chance, so it isn't matched exactly
WORDING_KINDS = {"how-to", "yes/no", "why", "comparison", "fact", "list"}   # kinds JEV can read from the wording (65 of 75 on dev)
READER_STANDARD = f"""You judge as a smart, careful reader with the general background the documents expect of their audience (here, {AUDIENCE}). You have that field's vocabulary but not its answers: you never fill a gap from experience. Anything subject-specific must come from the text. Every yes rests on an exact quote; no quote means no."""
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

HELPS = Choice(instructions="Would this passage help answer the question? Different wording counts. Code counts. Read only what the passage says.",
               criteria={"full": "The passage alone answers the whole question.",
                         "part": "The passage gives a real part of the answer: one needed fact, step or item, in any wording.",
                         "none": "The passage gives no part of the answer, even if it is on a related topic."})
usage = Counter()
times = Counter()
failures = Counter()
counting = threading.Lock()                           # several question types run at once: every count goes through this
scans = threading.BoundedSemaphore(JEV_SCANS_AT_ONCE)
help_cache = {}                                       # question -> {(file, start): JEV score}: one scan per question, reused
client, jev = None, None


def timed(stage):
    """Add a stage's seconds to the run's time record (Kanwal, 2026-11-01: time is recorded for every stage)."""
    def wrap(f):
        def run(*a, **k):
            t0 = time.perf_counter()
            try:
                return f(*a, **k)
            finally:
                with counting:
                    times[stage] += time.perf_counter() - t0
        return run
    return wrap


def ask(system, user, schema, model=JUDGE, effort="medium"):
    """One model judgment. Returns a parsed object, or None if the model declined or the reply didn't fit."""
    r = client.messages.parse(model=model, max_tokens=4000, system=system, messages=[{"role": "user", "content": user}],
                              output_format=schema, output_config={"effort": effort})
    key = "" if model == JUDGE else "small_"
    with counting:
        usage[key + "calls"] += 1
        usage[key + "in"] += r.usage.input_tokens
        usage[key + "out"] += r.usage.output_tokens
    out = None if r.stop_reason == "refusal" else r.parsed_output
    trace.record("model", model=model, effort=effort, prompt=user, reply=trace.reply_of(out), stop=r.stop_reason,
                 tokens_in=r.usage.input_tokens, tokens_out=r.usage.output_tokens)    # cost per check is read, not guessed
    return out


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
    other_answer: str = ""


class Answer(BaseModel):
    expected_answer: str


class Reader(BaseModel):
    verdict: str
    reason: str


def load_corpus():
    corpus, secs = {}, []
    for p in sorted(p for p in DOCS.iterdir() if p.suffix.lower() in READABLE):
        text = open(p, encoding="utf-8", newline="").read()
        corpus[p.name] = text
        secs += [{"doc": n, "start": a, "end": b, "text": text[a:b]} for n, a, b in sections(p.name, text, parse(p.name, text))]
    return corpus, secs


async def _scores(question, todo):
    gate = asyncio.Semaphore(JEV_AT_ONCE)

    async def score(c, sec):
        async with gate:
            try:
                r = await c.system_one(state={"question": question, "passage": sec["text"]}, questions={"answers": Noul(instructions=ASK)})
                with counting:
                    usage["jev_calls"] += 1
                    usage["jev_in"] += (r.usage.input_tokens or 0) if r.usage else 0
                return r.answers["answers"].noul
            except Exception as e:
                with counting:
                    usage["jev_failed"] += 1
                    failures[type(e).__name__] += 1
                return 1.0
    async with AsyncTypeSafeClient() as c:
        return await asyncio.gather(*[score(c, s) for s in todo])


@timed("jev scan")
def jev_pages(question, secs, skip=()):
    """Read every section for this question. Returns all that passed, best first. A failed call is passed on, never dropped.
    The async client: about 220 decisions a second, against 9 through the plain client (DECISIONS 2026-11-01)."""
    todo = [s for s in secs if (s["doc"], s["start"]) not in skip]
    with scans:
        got = asyncio.run(_scores(question, todo))
    scored = sorted(zip(got, range(len(todo))), key=lambda x: -x[0])
    return [todo[i] for k, (p, i) in enumerate(scored) if p >= CUTOFF or k < MIN_PAGES]


AUXILIARY = re.compile(r"(?i)^(is|are|was|were|am|do|does|did|can|could|should|would|will|has|have|had|must|may)\b")


def kind_of(question):
    """A question opening with is, can, does and so on is yes/no: no model needed. Otherwise JEV reads the wording."""
    if AUXILIARY.match(question.strip()):
        return "yes/no"
    return jev.system_one(state={"question": question}, questions={"kind": KIND}).answers["kind"].choice


def span_at(sec, quote, corpus):
    pos = locate(quote, corpus[sec["doc"]], sec["start"], sec["end"])
    if not pos:
        if quote and quote.strip():
            trace.record("quote not in the file: thrown away", doc=sec["doc"], section_start=sec["start"], quote=quote)
        return None
    a, b = clean_span(corpus[sec["doc"]], *pos)
    return {"doc": sec["doc"], "start": a, "end": b, "text": corpus[sec["doc"]][a:b]} if a < b else None


def solve(row, used):
    """The answer and its marked parts, written from the whole sections, so nothing beside a quote is missed (finding: qw-003)."""
    text = "\n\n---\n\n".join(s["text"] for s in used)
    return ask(READER_STANDARD + "\nWrite plainly and directly. Never say 'the text', 'the passage' or 'according to'.",
               f"Question: {row['query']}\n\nPassages:\n{text}\n\nanswer: the ideal short answer, from these passages only. "
               "parts: for each separate fact the answer needs, the shortest exact text copied character for character. "
               f"Every part of the question needs its own text. Give what {READER} needs to actually do what is asked: if the next lines hold the "
               "option, command or remaining items, include them. Leave out anything the answer doesn't need, such as status messages. A log line, import line or data value is a part only if the question is about that line. "
               "Each entry must be understandable alone: if it says 'they' or 'it', widen it to what that refers to. A list's lead-in "
               "joins the first item. missing: any part of the question these passages do not answer; empty if none.", Solved)


async def _help_scores(question, secs):
    gate = asyncio.Semaphore(JEV_AT_ONCE)

    async def score(c, sec):
        async with gate:
            try:
                r = await c.system_one(state={"question": question, "passage": sec["text"]}, questions={"helps": HELPS})
                with counting:
                    usage["jev_calls"] += 1
                    usage["jev_in"] += (r.usage.input_tokens or 0) if r.usage else 0
                p = r.answers["helps"].probabilities
                return p.get("full", 0) + p.get("part", 0)
            except Exception as e:
                with counting:
                    usage["jev_failed"] += 1
                    failures[type(e).__name__] += 1
                return 1.0
    async with AsyncTypeSafeClient() as c:
        return await asyncio.gather(*[score(c, s) for s in secs])


def help_scores(question, secs):
    """JEV's 'does this help?' score for each section. A question's sections are scanned once: copies and missing items reuse it."""
    with counting:
        have = dict(help_cache.get(question, {}))
    todo = [s for s in secs if (s["doc"], s["start"]) not in have]
    if todo:
        with scans:
            got = asyncio.run(_help_scores(question, todo))
        have.update({(s["doc"], s["start"]): p for s, p in zip(todo, got)})
        with counting:
            help_cache.setdefault(question, {}).update(have)
    return [have[(s["doc"], s["start"])] for s in secs]


@timed("jev scan")
def jev_bands(question, secs):
    """Kanwal's three bands. Below DROP_BELOW: dropped. Up to KEEP_FROM: Sonnet decides. From KEEP_FROM: kept, and a small model
    only finds the words. Best scores first, at most MAX_PAGES in all."""
    scored = sorted(zip(help_scores(question, secs), range(len(secs))), key=lambda x: -x[0])[:MAX_PAGES]
    high, middle = [secs[i] for p, i in scored if p >= KEEP_FROM], [secs[i] for p, i in scored if DROP_BELOW <= p < KEEP_FROM]
    trace.record("JEV bands", question=question, of=len(secs),
                 high=[(secs[i]["doc"], secs[i]["start"], round(p, 3)) for p, i in scored if p >= KEEP_FROM],
                 middle=[(secs[i]["doc"], secs[i]["start"], round(p, 3)) for p, i in scored if DROP_BELOW <= p < KEEP_FROM])
    return high, middle


@timed("find copies, including its scan")
def find_copies(row, spans, used, secs, corpus, pool, others=False, facts=None):
    """Every other place that gives a needed part. The question is whether a page helps answer, in any wording, the way the
    keys were marked by hand; not whether it repeats one sentence. The home section is read too: answers repeat inside it.
    With others=True (one-place answers), each page is also asked for a different answer that is right too (review: qw-008).
    With facts (one plain sentence per piece), pages are asked for the fact, not one page's wording of it: a piece quoted from the
    cookies page ('see the defined cookies in the docs UI at /docs') matched no page without cookies (trace, DECISIONS 2026-11-06)."""
    high, middle = jev_bands(row["query"], secs)
    numbered = "\n".join(f"{i}. {t}" for i, t in enumerate(facts or [s["text"] for s in spans], 1))
    also = (" other_answer: if this passage gives a different answer to the question that is also complete and correct, not a "
            "copy of the needed parts, quote it exactly, understandable alone; otherwise leave it empty.") if others else ""

    def judge(item):
        sec, model = item
        r = ask(READER_STANDARD, f"Question: {row['query']}\n\nNeeded parts:\n{numbered}\n\nPassage ({sec['doc']}):\n{sec['text']}\n\n"
                "Which numbered parts does this passage give, in any wording? Different wording counts, and code counts. For each, give its "
                "number and the shortest exact quote, understandable alone: it must say what it is about. It must concern the same feature as the "
                "question. A related topic, a shared name or a similar line of code is not enough. If none, return an empty list." + also,
                Copies, model=model)
        return sec, (r.stated if r else []), (r.other_answer if r and others else "")
    todo = [(s, SMALL) for s in high] + [(s, JUDGE) for s in middle]
    found, bad, alternatives = [[] for _ in spans], 0, []
    for sec, stated, other in pool.map(judge, todo):
        alt = span_at(sec, other, corpus) if other.strip() else None
        if alt:
            alternatives.append(alt)
        for s in stated:
            span = span_at(sec, s.quote, corpus)
            if span and 1 <= s.piece <= len(spans):
                found[s.piece - 1].append(span)
            else:
                bad += 1
    for piece, span in zip(found, spans):               # exact repeats, in the sections that passed
        if len(span["text"]) >= MIN_EXACT:
            piece += [c for c in exact_copies(span["text"], corpus)
                      if any(s["doc"] == c["doc"] and s["start"] <= c["start"] < s["end"] for s in high + middle)]
    for i, f in enumerate(found, 1):
        if len(f) > MAX_COPIES:
            trace.record("copies cut by the limit", question=row["query"], piece=i, found=len(f), kept=MAX_COPIES,
                         dropped=[(c["doc"], c["start"]) for c in f[MAX_COPIES:]])
    found = [f[:MAX_COPIES] for f in found]
    if others:
        row["_alternatives"] = alternatives
    return found, f"JEV kept {len(high)} and sent {len(middle)} of {len(secs)} sections to the judge, {sum(map(len, found))} copies, {bad} bad quotes"


@timed("proof of absence, including its scan")
def absent(what, row, secs, pool, prompt, skip=()):
    """Proof of absence: every section read by JEV, the likely ones judged. Any yes with a real quote fails."""
    words = sorted({w.lower() for t_ in (row.get("search_terms") or []) for w in t_.split() if len(w) > 2}) or key_terms(what)
    if not words:
        return False, "no search words"
    passed = jev_pages(what, secs, skip=skip)
    pages = passed[:MAX_PAGES]

    def check(sec):
        r = ask(READER_STANDARD, f"{prompt}: {what}\n\nPassage ({sec['doc']}):\n{sec['text']}\n\nQuote the exact words if yes. If not, answer no.", Verdict)
        return bool(r and r.yes and r.quote and r.quote in sec["text"])
    found = [s for s, ok in zip(pages, pool.map(check, pages)) if ok]
    hits = len(found)
    counts = {w: sum(w in s["text"].lower() for s in secs) for w in words[:12]}
    return not hits, f"Search terms and sections matched: {counts}. JEV passed {len(passed)} of {len(secs)} sections, {len(pages)} judged, {hits} answered it{': ' + found[0]['doc'] if found else ''}."


def alone_answers(row, used):
    """Two-piece rows: if one section answers the whole question, it isn't really two pieces."""
    for sec in used:
        r = ask(READER_STANDARD, f"Question: {row['query']}\n\nPassage:\n{sec['text']}\n\nDoes this passage alone answer the whole question? Quote if yes.", Verdict)
        if r and r.yes:
            return True
    return False


def expected(row, spans, how="Write the ideal short answer, as a direct reply to the person. Claim only what these facts state. "
             "Don't mention anything that isn't covered, and don't refer to the facts themselves."):
    text = "\n---\n".join(g["text"] for g in spans)
    r = ask(READER_STANDARD, f"Question: {row['query']}\n\nFacts:\n{text}\n\n{how}", Answer)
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
        answer = expected(row, spans, "The question assumes something wrong. Correct it using only these facts, in one or two direct "
                          "sentences. Don't mention or refer to the facts themselves.")
        verdict, why = reader_check(row["query"], answer, spans)
        if verdict != "TRUE":
            return None, f"reader check {verdict}: {why[:80]}"
        claim = (row.get("absent_part") or "").strip()
        if not claim:
            return None, "the wrong assumption isn't stated"
        home = {(s["doc"], s["start"]) for s in used}
        ok, note = absent(claim, row, secs, pool, "Does this passage clearly state that the following is true? Answer no if it shows "
                          "the opposite, or doesn't address it. The statement", skip=home)
        if not ok:
            return None, f"another section supports the assumption: {note[-60:]}"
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


class Dropped(BaseModel):
    numbers: list[int]


def drop_unneeded(row, spans):
    """The drop test (Gate 1 finding 1): a part the question can be fully answered without doesn't belong in the key."""
    if len(spans) < 2:
        return spans
    listed = "\n".join(f"{i}. {s['text']}" for i, s in enumerate(spans, 1))
    r = ask(READER_STANDARD, f"Question: {row['query']}\n\nParts:\n{listed}\n\nWhich numbered parts could be removed and the question "
            "would still be fully answered by the rest? Include a part that gives a second way when the question asks for one way, and a part "
            "that only repeats or surrounds another. Empty if every part is needed.", Dropped)
    keep = [s for i, s in enumerate(spans, 1) if not r or i not in r.numbers]
    return keep or spans


def lettered(used):
    return "\n\n".join(f"Passage {chr(65 + i)}:\n{s['text']}" for i, s in enumerate(used))


def natural_pair(row, used):
    """Sections joined by 'and' are not a question with several parts."""
    r = ask(READER_STANDARD, f"Question: {row['query']}\n\n{lettered(used)}\n\nWould {READER} "
            "doing one real task ask this as one question? A shared name alone doesn't count: answer no if separate topics that merely "
            "mention the same tool are joined together, or if the shared name means different things in the passages, such as two "
            "different example classes with the same name. If yes, quote the shared task from each passage.", Verdict)
    return bool(r and r.yes)


def real_comparison(row, used):
    """A comparison sets two things against each other on one point; two topics side by side are not one (review: qw-050, 052)."""
    r = ask(READER_STANDARD, f"Question: {row['query']}\n\n{lettered(used)}\n\nTo answer, must a reader set two things against each other "
            "on the same point, using a fact from each passage? Answer no if it puts two separate topics side by side, or if one passage alone "
            "already states the difference. If yes, quote the point compared from each passage.", Verdict)
    return bool(r and r.yes)


def asks_for_items(question):
    """A list question asks for several items, options or ways, not how one thing works (review: qw-047, 049)."""
    r = ask(READER_STANDARD, f"Question: {question}\n\nDoes this question ask for several items, options or ways, rather than how one thing "
            "works or one single fact? Quote the words that ask for them if yes.", Verdict)
    return bool(r and r.yes)


def stands_alone(span):
    """Marked text opening with 'This' or 'It' must still make sense alone: 3 clean rows of 44 open that way and are fine."""
    r = ask(READER_STANDARD, f"Text: {span['text']}\n\nRead alone, with nothing before it, is it clear what this text is about? "
            "Answer no if 'this', 'it' or 'they' points at something it never names. Quote the words that name it if yes.", Verdict)
    return not r or r.yes


class Wider(BaseModel):
    quote: str


def widen(row, span, home, corpus):
    """Marked text that points back ('This means...') is re-quoted from its own section to include what it points at. The wider
    quote must exist exactly and contain the part; otherwise the row is rejected. Nothing is repaired by hand."""
    sec = next((s for s in home if s["doc"] == span["doc"] and s["start"] <= span["start"] < s["end"]), None)
    if sec is None:
        return None
    r = ask(READER_STANDARD, f"Question: {row['query']}\n\nPart: {span['text']}\n\nSection:\n{sec['text']}\n\nThis part opens by pointing "
            "back at earlier text. Copy, character for character, the shortest text from the section that contains the whole part and "
            "names what it points at.", Wider)
    w = span_at(sec, r.quote, corpus) if r else None
    if w and w["start"] <= span["start"] and w["end"] >= span["end"] and stands_alone(w):
        return w
    return None


class Repeats(BaseModel):
    numbers: list[int]


@timed("missing pieces, including its scan")
def missing_pieces(row, spans, used, secs, corpus, pool):
    """A scattered answer must be whole across all the documents. A further item another section gives joins the key, or a
    setup that finds it would lose marks. Returns (spans, items added), or (None, count) when too many are missing to mark."""
    home = {(s["doc"], s["start"]) for s in used}
    high, middle = jev_bands(row["query"], [s for s in secs if (s["doc"], s["start"]) not in home])
    listed = "\n".join(f"- {s['text']}" for s in spans)

    def judge(sec):
        r = ask(READER_STANDARD, f"Question: {row['query']}\n\nParts already in the answer:\n{listed}\n\nPassage ({sec['doc']}):\n{sec['text']}\n\n"
                "Does this passage give a further item the question asks for, which none of the listed parts gives? Answer no if it repeats a "
                "listed part in other words, or is only related. If yes, quote the item exactly, understandable alone.", Verdict)
        return sec, r
    extra = []
    for sec, r in pool.map(judge, high + middle):
        s = span_at(sec, r.quote, corpus) if r and r.yes else None
        if s and s["text"] not in {x["text"] for x in spans + extra}:
            extra.append(s)
    if extra:                                          # two pages giving the same new item are one piece, not two
        numbered = "\n".join(f"{i}. {s['text']}" for i, s in enumerate(spans + extra, 1))
        r = ask(READER_STANDARD, f"Question: {row['query']}\n\nItems:\n{numbered}\n\nWhich numbered items give the same item as an earlier "
                "number, in any wording? Empty if none.", Repeats)
        extra = [s for i, s in enumerate(extra, len(spans) + 1) if not r or i not in r.numbers]
    if len(extra) > MAX_EXTRA:
        return None, len(extra)
    return spans + extra, len(extra)


def other_answers(row, alternatives, pool):
    """Another page's different answer counts only if it answers the whole question by itself."""
    def whole(a):
        r = ask(READER_STANDARD, f"Question: {row['query']}\n\nText: {a['text']}\n\nUsing only this text, does it give a complete and correct "
                "answer to the question? Quote the words that answer it if yes.", Verdict)
        return bool(r and r.yes)
    return [a for a, ok in zip(alternatives, pool.map(whole, alternatives)) if ok]


NOW_KINDS = {"how-to", "fact", "exact term", "list"}  # questions about how to do something now, not about what changed


def outdated(row, span, home, corpus):
    """An answer must not be the old way when the documents say it was replaced (review: qw-006). Asked only where the section
    or a heading above it says deprecated, replaced by or no longer; 'used to' and 'previously' alone gave false alarms."""
    sec = next((s for s in home if s["doc"] == span["doc"] and s["start"] <= span["start"] < s["end"]), None)
    if not sec:
        return False
    trail = heading_trail(corpus[sec["doc"]], sec["start"] + 1)
    if not OUTDATED.search(sec["text"] + " " + trail):
        return False
    r = ask(READER_STANDARD, f"Marked part: {span['text']}\n\nHeadings above the section: {trail}\n\nSection:\n{sec['text']}\n\nDo the section or the "
            "headings above it describe the way in the marked part as deprecated, or replaced by another way that should be used now? "
            "Answer no if they describe something else as deprecated. Quote the words if yes.", Verdict)
    return bool(r and r.yes)


def real_chain(row, used):
    """A chain: the first step's answer is needed for the second, so the second can't be answered from its passage alone."""
    r = ask(READER_STANDARD, f"Question: {row['query']}\n\nPassage B:\n{used[-1]['text']}\n\nTake the last step of this question on its own. Can a "
            "reader answer it from passage B without first knowing the answer to the earlier step? If yes, quote it.", Verdict)
    if r and r.yes:
        return False
    r = ask(READER_STANDARD, f"Question: {row['query']}\n\nPassage A:\n{used[0]['text']}\n\nPassage B:\n{used[-1]['text']}\n\nDoes the later step take a "
            "specific result of the earlier step as its input? Answer no if these are two separate facts joined together, or steps simply done "
            "one after another (write a file, then run it) where the later step needs nothing the earlier one produces. If yes, quote the "
            "result from A and where B uses it.", Verdict, effort="high")
    return bool(r and r.yes)


def real_order(row, used):
    """Chronology across passages: the conclusion must rest on an order or a time stated in both, not on any two facts."""
    r = ask(READER_STANDARD, f"Question: {row['query']}\n\nPassage A:\n{used[0]['text']}\n\nPassage B:\n{used[1]['text']}\n\nDoes the answer depend on when "
            "things happen: an order of events, dates or versions stated in both passages, so that no single passage gives the conclusion? "
            "If yes, quote the order or time from each.", Verdict)
    return bool(r and r.yes)


def complete(row, answer, spans, used, corpus):
    """Is anything left out? The answer is compared with the whole sections, and what's missing joins the key."""
    text = "\n\n---\n\n".join(s["text"] for s in used)
    r = ask(READER_STANDARD, f"Question: {row['query']}\nAnswer: {answer}\n\nPassages:\n{text}\n\nWould {READER} who read only this answer lack "
            "something the passages state and the question asks for, such as the name of the thing, the option to set, or remaining items? "
            "If yes, set yes and quote exactly the missing words. If it's complete, answer no.", Verdict)
    if not (r and r.yes):
        return spans, False
    extra = next((s for s in (span_at(sec, r.quote, corpus) for sec in used) if s), None)
    return (spans + [extra], True) if extra and extra["text"] not in {s["text"] for s in spans} else (spans, False)


def whole_copies(row, answer, copies, pool):
    """A copy of a one-piece answer must carry all of it. A copy holding half is not a copy: 'any one place' would be false."""
    def holds(c):
        return reader_check(row["query"], answer, [c])[0] == "TRUE"
    return [c for c, ok in zip(copies, pool.map(holds, copies)) if ok]


def piece_copies(row, piece, copies, pool, secs, answer, fact=None):
    """A copy of one needed part must give the same needed fact. Removing a real copy is as unfair as keeping a false one: a setup
    that finds it would lose marks. So the judge leans to yes, and says no only for another fact or another feature. The same
    words on another page are judged too, with their section: an identical import line on an unrelated page is not the answer
    (third review). A copy that opens by pointing back must make sense alone, as a marked part must."""
    def same(c):
        if c["doc"] == piece["doc"] and c["start"] == piece["start"]:
            return True
        if leans_back(c["text"]) and not stands_alone(c):
            return False
        around = next((s["text"] for s in secs if s["doc"] == c["doc"] and s["start"] <= c["start"] < s["end"]), "")
        r = ask(READER_STANDARD, f"Question: {row['query']}\nExpected answer: {answer}\n\nNeeded part: {fact or piece['text']}\n\nPossible copy: {c['text']}\n\n"
                f"The section it sits in (document {c['doc']}):\n{around}\n\nWould a reader who finds this copy, in its section, get the same needed fact for "
                "this answer as from the needed part? Different wording counts, and code counts. Answer no only if it gives a different fact, "
                "is about a different feature, or doesn't contain the fact. Quote the words if yes.", Verdict)
        return not r or r.yes
    return [c for c, ok in zip(copies, pool.map(same, copies)) if ok]


def real_exclusion(row, recipe, spans):
    """Ruling something out must change the answer: with the exclusion taken away, the excluded passage would also be right."""
    if recipe.tags != ("exclusion",):
        return True
    if recipe.name == "exclusion-claim":
        r = ask(READER_STANDARD, f"Question: {row['query']}\nRuled out: {row['excluded']}\n\nIs the ruled-out thing a specific feature, option or behaviour "
                "that the question really sets apart, the way 'does X do A but not B' does, so a reader who missed it would answer wrongly? "
                "Quote the words that set it apart.", Verdict)
        return bool(r and r.yes)
    trap = row["trap_quote"].strip()
    if len(trap) < 30 or any(trap in s["text"] or s["text"] in trap for s in spans):
        return False
    r = ask(READER_STANDARD, f"Question: {row['query']}\nRuled out: {row['excluded']}\nPassage about it: {trap}\nAnswer given: "
            + " | ".join(s["text"] for s in spans) + "\n\nIf the words ruling it out were removed from the question, would this passage "
            "be a correct answer too, so that the exclusion really changes what counts? Answer no if the question is about example data rather "
            "than how something works, or if the ruled-out thing has so little to do with what is asked that nobody would need to rule it out. "
            "Quote the words that make it so.", Verdict)
    return bool(r and r.yes)


def real_link(row, used):
    """Two sections must share a real subject: one quote from each, each found in its section."""
    quotes = row.get("link_quotes") or []
    return len(quotes) >= 2 and all(any(q.strip() and q.strip() in s["text"] for q in quotes) for s in used)


def too_long(row):
    limit = LENGTHS.get(row.get("length"), (0, 0))[1]
    return bool(limit) and len(row["query"].split()) > limit


def real_question(row):
    """Would a person really ask this? The writer sees one passage, so some questions are that passage turned around."""
    r = ask(READER_STANDARD, f"Question: {row['query']}\n\nCould {READER} who has not read these documents really ask this? A short or keyword question is "
            "fine, a question on a narrow detail is fine, and a wrong assumption inside it is fine. Answer no only if one of these clearly applies: "
            "anyone in the field already knows the answer without any documents; it hangs on sample data or example names that only make sense "
            "after reading the documents; it joins unrelated things nobody would ask together; or it can't be understood alone, because it "
            "leaves out what it refers to and could mean several different things. Otherwise answer yes. "
            "If no, quote the words that show which one applies.", Verdict)
    return not r or r.yes


def build_row(row, recipe, secs, corpus, pool):
    """One written row to one checked row, or (None, reason). Free checks first, then the paid ones."""
    if row.get("failed"):
        return None, "writer failed"
    if row.get("skip") or not row.get("query"):
        return None, "writer skipped"
    if too_long(row):
        return None, "longer than its length allows"
    by_text = {s["text"]: s for s in secs}
    used = [by_text.get(c) for c in row["contexts"]]
    if not all(used):
        return None, "section not matched"
    kind = recipe.kind
    if recipe.kind == "yes/no" and not AUXILIARY.match(row["query"].strip()):
        return None, "kind check: a yes/no question must open like one"
    if recipe.name == "exact term":
        term = row.get("term", "").lower()
        if not term or term in row["query"].lower() or term not in row["answer"].lower():
            return None, "exact term: the name must be the answer, not in the question"
        if not any(in_prose(term, s["text"]) for s in used):
            return None, "exact term: a name from example code"
    elif recipe.kind in WORDING_KINDS and recipe.kind != "list" and "Web search" not in row.get("style", ""):   # keywords show no kind
        said = kind_of(row["query"])
        if recipe.tags or recipe.outcome != "answer":
            kind = said if said in WORDING_KINDS else kind      # a trap sits on whatever kind the question really is
        elif said != recipe.kind:
            return None, f"kind check: asked for {recipe.kind}, JEV read {said}"
    base = {"question": row["query"], "source": "ragas-written", "kind": kind, "tags": list(recipe.tags), "evidence": [],
            "persona": row.get("persona", "")}
    proved, trap_note = trap_proof(row, recipe, used, corpus)
    if not proved:
        return None, "trap not shown"
    if not real_question(row):
        return None, "not a question a person would ask"
    if recipe.kind == "list" and not recipe.tags and not asks_for_items(row["query"]):
        said = kind_of(row["query"])                   # the key stands; only the label was wrong (review: qw-047, 049)
        base["kind"] = said if said in WORDING_KINDS and said != "list" else "how-to"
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
        if not natural_pair(row, used):
            return None, "not really two pieces: stitched together"
        if recipe.name == "comparison" and not real_comparison(row, used):
            return None, "not a comparison: two topics side by side"
        if recipe.kind == "chained" and not real_chain(row, used):
            return None, "not a chain: the last step stands alone"
        if recipe.name == "chronology-across" and not real_order(row, used):
            return None, "not chronology: no order or time in both"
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
    spans = drop_unneeded(row, spans)
    if "paraphrase" in recipe.tags and shared_words(row["query"], " ".join(s["text"] for s in spans)) > MAX_PARAPHRASE:
        return None, "paraphrase repeats the text"
    if two and len({s["doc"] for s in spans}) < 2:
        return None, "not really two pieces: quotes from one place"
    for i, s in enumerate(spans):
        if leans_back(s["text"]) and not stands_alone(s):
            wider = widen(row, s, home, corpus)
            if not wider:
                return None, "a marked part leans on the text before it"
            spans[i] = wider
    if not real_exclusion(row, recipe, spans):
        return None, "exclusion changes nothing"
    if recipe.kind in NOW_KINDS and not recipe.tags and any(outdated(row, s, home, corpus) for s in spans):
        return None, "the answer is a way the documents say was replaced"
    notes = [trap_note] if trap_note else []
    if recipe.outcome == "partly":
        ok, note = absent(row.get("absent_part") or row["query"], row, secs, pool, "Does this passage answer this, fully or in part")
        if not ok:
            return None, "proof of absence failed: second part is answered"
        notes.append(f"Not in the documents: {row.get('absent_part')} {note}")
        answer = row["answer"]
    else:
        answer = expected(row, spans)                   # from the final parts, so the answer can't claim more than the key
        spans, grew = complete(row, answer, spans, home, corpus)
        if recipe.link in ("gather", "subject") or recipe.kind == "list" or recipe.name in ("exclusion-list", "exclusion-elsewhere"):
            spans, added = missing_pieces(row, spans, home, secs, corpus, pool)   # every item, wherever it is (review: qw-074, 076)
            if spans is None:
                return None, f"too scattered to mark whole: {added} more items elsewhere"
            if added:
                notes.append(f"{added} further items found elsewhere joined the key")
            grew = grew or bool(added)
        if grew:                                        # what was added must be needed too (review: complete ran after the drop test)
            spans = drop_unneeded(row, spans)
            answer = expected(row, spans)
        if recipe.link in SPREAD_LINKS and len({s["doc"] for s in spans}) < GATHER_FILES:
            return None, "not scattered: every item is in one file"
        if says_silent(answer):
            return None, "says the documents are silent, without proof"
    if writer_voice(answer):
        return None, "writer voice in the answer"
    verdict, why = reader_check(row["query"], answer, spans)
    if verdict == "FALSE" or (verdict != "TRUE" and recipe.outcome == "answer"):
        return None, f"reader check {verdict}: {why[:80]}"
    many = len(spans) > 1
    copies, note = find_copies(row, spans, home, secs, corpus, pool, others=not many)
    notes.append(note)
    if not many:
        copies = [whole_copies(row, answer, copies[0], pool)]
    copies = [piece_copies(row, s, c, pool, secs, answer) for s, c in zip(spans, copies)]
    if not many:
        extra = other_answers(row, row.pop("_alternatives", []), pool)
        if extra:
            copies[0] += extra
            notes.append(f"{len(extra)} other right answers elsewhere joined the key")
    gold = [{**g, "piece": i} if many else g for i, (s, extra) in enumerate(zip(spans, copies), 1)
            for g in [s] + extra]
    gold = dedupe(gold)
    if many and len({g["piece"] for g in gold}) < 2:
        return None, "pieces collapsed into one"
    out = {**base, "type": "lookup", "gold": gold, "reference_answer": gold[0]["text"], "expected_answer": answer, "note": "; ".join(notes)}
    if len(gold) > 1:
        out["gold_mode"] = "all" if many else "any"
    if recipe.link in SPREAD_LINKS and not spread_out(out):  # with its copies, one file could still answer it all
        return None, "not scattered: one file holds every piece"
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


def spent():
    """This run's cost so far. Sonnet is exact from token counts; JEV uses the unconfirmed price."""
    return (usage["in"] * 2 / 1e6 + usage["out"] * 10 / 1e6 + usage["small_in"] * 0.1 / 1e6 + usage["small_out"] * 0.5 / 1e6
            + usage["jev_in"] * 0.042 / 1e6)


def load_saved():
    """Results kept from earlier runs: a question whose checks haven't changed is never marked twice."""
    path = WORK / "marked.jsonl"
    saved = [json.loads(line) for line in open(path, encoding="utf-8")] if path.exists() else []
    return {r["question"]: r for r in saved if r["version"] == CHECKS_VERSION}


def main():
    global client, jev
    started = time.perf_counter()
    for line in open(ROOT / ".env", encoding="utf-8"):
        if "=" in line:
            k, v = line.strip().split("=", 1)
            os.environ.setdefault(k, v)
    client, jev = anthropic.Anthropic(max_retries=8), TypeSafeClient()   # retries ride out rate limits
    print("trace:", trace.start(WORK, "mark"))
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", type=int, default=0, help="rows per recipe; 0 uses the target mix")
    ap.add_argument("--in", dest="infile", default="written.jsonl")
    ap.add_argument("--out", default="gate1.jsonl")
    ap.add_argument("--budget", type=float, required=True, help="stop when this run has spent this many dollars")
    ap.add_argument("--only", default="", help="recipes to mark, comma separated; saved results stand for the rest")
    a = ap.parse_args()
    rows = [json.loads(line) for line in open(WORK / a.infile, encoding="utf-8")]
    corpus, secs = load_corpus()
    kept, log = [], []
    saved = load_saved()
    only = set(a.only.split(",")) if a.only else None
    stopped, halted, writing = [], [], threading.Lock()
    by_recipe = {r.name: ([], []) for r in RECIPES}       # kept and log per type, joined in recipe order at the end

    def mark_recipe(recipe, pool, rows_pool, out):
        kept_r, log_r = by_recipe[recipe.name]
        todo, n, target = [r for r in rows if r["recipe"] == recipe.name], 0, a.keep or MIX[recipe.name]
        for row in [r for r in todo if r.get("query") in saved]:
            s = saved[row["query"]]
            log_r.append({"recipe": recipe.name, "outcome": s["why"], "question": row["query"]})
            if s["built"] and n < target:
                n += 1
                kept_r.append(s["built"])
        todo = [r for r in todo if r.get("query") not in saved and not r.get("failed")]
        while todo and n < target and (only is None or recipe.name in only) and not halted:
            if spent() >= a.budget:
                stopped.append(recipe.name)
                break
            batch, todo = todo[:ROWS_AT_ONCE], todo[ROWS_AT_ONCE:]

            def one(row):
                try:
                    return build_row(row, recipe, secs, corpus, pool)
                except anthropic.APIError as e:
                    return None, f"API error {type(e).__name__}: {str(e)[:160]}"
            results = list(rows_pool.map(one, batch))
            if any("usage limits" in why for _, why in results):   # the account's spending limit: nothing more can run
                halted.append(True)
                return
            for row, (built, why) in zip(batch, results):
                log_r.append({"recipe": recipe.name, "outcome": why, "question": row.get("query") or ""})
                print(f"{recipe.name:20} {why[:70]:70} {str(row.get('query'))[:50]}  ${spent():.2f}", flush=True)
                if row.get("query") and not why.startswith("API error"):
                    with writing:
                        out.write(json.dumps({"version": CHECKS_VERSION, "question": row["query"], "why": why, "built": built}, ensure_ascii=False) + "\n")
                        out.flush()
                if built and n < target:
                    n += 1
                    kept_r.append(built)

    with ThreadPoolExecutor(64) as pool, ThreadPoolExecutor(ROWS_AT_ONCE * RECIPES_AT_ONCE) as rows_pool, \
            ThreadPoolExecutor(RECIPES_AT_ONCE) as recipes_pool, open(WORK / "marked.jsonl", "a", encoding="utf-8") as out:
        for f in [recipes_pool.submit(mark_recipe, r, pool, rows_pool, out) for r in RECIPES]:
            f.result()                                    # an error in any type stops the run here, not silently
    if halted:
        raise SystemExit("STOPPED: the Anthropic account reached its usage limit. Raise it in the console, then rerun; "
                         "results saved so far are reused.")
    for name in (r.name for r in RECIPES):
        kept += by_recipe[name][0]
        log += by_recipe[name][1]
    if stopped:
        print(f"STOPPED at the ${a.budget:.2f} budget")
    with open(WORK / "spend.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"sonnet": round(usage["in"] * 2 / 1e6 + usage["out"] * 10 / 1e6, 2), "jev": round(usage["jev_in"] * 0.042 / 1e6, 2)}) + "\n")
    total = sum(sum(json.loads(line).values()) for line in open(WORK / "spend.jsonl", encoding="utf-8"))
    print(f"this run ${spent():.2f}, recorded total ${total:.2f}; JEV failures {dict(failures)}")
    ids = [{"id": f"qw-{i:03d}", **r} for i, r in enumerate(kept, 1)]
    split = assign_splits([(r["id"], r["type"]) for r in ids])
    ids = [{**r, "split": split[r["id"]]} for r in ids]
    path = WORK / a.out
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in ids), encoding="utf-8")
    (WORK / "mark_log.json").write_text(json.dumps(log, indent=1, ensure_ascii=False), encoding="utf-8")
    review_page(ids, log, ROOT / "docs" / "GATE1_REVIEW.md")
    print(Counter(re.sub(r":.*", "", x["outcome"]) for x in log))
    several = [r for r in ids if r.get("gold_mode") == "all"]
    print(f"several-pieces rows with pieces in different files: {sum(map(spread_out, several))} of {len(several)}")
    (WORK / "run_log.json").write_text(json.dumps({"seconds_by_stage": {k: round(v, 1) for k, v in times.items()},
                                                   "seconds_total": round(time.perf_counter() - started, 1), "usage": usage,
                                                   "kept": len(ids), "processed": len(log)}, indent=1), encoding="utf-8")
    print({k: round(v) for k, v in times.items()}, f"total {time.perf_counter() - started:.0f}s")
    print(dict(usage), f"Sonnet ${usage['in'] * 2 / 1e6 + usage['out'] * 10 / 1e6:.2f}, JEV ${usage['jev_in'] * 0.042 / 1e6:.2f}")
    check_questions.FILES = {str(path.relative_to(ROOT)).replace(os.sep, "/"): ("qw-", CORPUS)}
    check_questions.main()


if __name__ == "__main__":
    main()
