# The composer: questions that need several pages (DECISIONS 2026-11-05). Every piece is proven before it is used (MuSiQue's
# order). Chains: two proven one-page questions joined where answer 1 names what question 2 asks about. Spread questions: the
# planner (Kanwal's plan-first design: persona, summaries, worked examples) writes the question, and each chosen section proves
# its own part of it. Any documents folder (settings.CORPUS). Needs the writer environment.
#   WRITER_CORPUS=squad python -m evaluation.writer.generate write --only pool --per-recipe 250 --out pool_written.jsonl
#   python -m evaluation.writer.compose prove --budget 3     light proof of each pool question -> pool.jsonl
#   python -m evaluation.writer.plan groups / plan            the persona's spread questions -> plans.jsonl
#   python -m evaluation.writer.compose link --budget 2      chains between proven questions, parts for each planned one -> links.jsonl
#   python -m evaluation.writer.compose write                the writer words each chain -> composed_written.jsonl
#   python -m evaluation.writer.compose check --budget 8     the full checks -> composed.jsonl and docs/COMPOSED_REVIEW.md
import argparse
import asyncio
import json
import random
import re
from concurrent.futures import ThreadPoolExecutor

from pydantic import BaseModel

from pathlib import Path

from evaluation import confirmation
from evaluation.writer import prompts, trace, wording
from evaluation.writer.prompts import fill
from evaluation.writer.settings import LENGTHS, WORK
from evaluation.writer.spans import heading_trail

P = prompts.FOLDER                                    # the prompts, as versioned files (DECISIONS section 4)
LENGTH_RULE = P / "length_rule_v1.txt"

HUB_SHARE = 0.03                                      # a name in more than 3% of sections means everything (as in the read step)
CHAIN_PER_ANSWER = 3                                  # chains kept per proven answer, so one popular name doesn't fill the set
LINK_TOP = 5                                          # closest questions in other files shortlisted per answer, by meaning
MIN_PIECES, MAX_PIECES = 2, 4                         # pieces per question (Kanwal agreed 2 to 4)
SAME_SIM = 0.7                                        # planned questions this close by meaning are judged for asking the same thing
EMBEDDER = "sentence-transformers/all-mpnet-base-v2"  # the read step's model; outside the comparison


def has(name, text):
    """Whole-word match, any case: 'Jane' is in 'Jane's book' but not in 'Janet'."""
    return bool(re.search(r"(?<!\w)" + re.escape(name) + r"(?!\w)", text, re.I))


def hubs(names, texts):
    """Names found in more than HUB_SHARE of all sections: the tool's own name, 'the Company'. They link everything to everything."""
    limit = max(2, int(HUB_SHARE * len(texts)))
    return {n for n in names if sum(has(n, t) for t in texts) > limit}


def names_in(text, names, common):
    return sorted({n for n in names if len(n) > 2 and n not in common and has(n, text)})


# ---------- stage 3: light proof ----------

def prove(rows, secs, corpus, notes, common, mark, pool=None, over=lambda: False):
    """A pool question is proven when its quote is in the file exactly and the careful reader finds the answer TRUE from that
    quote alone. Its names are the read step's names for its section that its answer or quote states. Returns (proven, outcomes)."""
    by_text = {s["text"]: s for s in secs}

    def one(k):
        row = rows[k]
        sec = by_text.get((row.get("contexts") or [""])[0])
        if row.get("failed") or row.get("skip") or not row.get("query"):
            return None, "writer skipped"
        if not sec:
            return None, "section not matched"
        if over():
            return None, "not checked: budget reached"
        limit = LENGTHS.get(row.get("length"), (0, 0))[1]
        if limit and len(row["query"].split()) > limit:
            return None, "longer than its length allows"
        span = mark.span_at(sec, row.get("quote") or "", corpus)
        if not span:
            return None, "quote not in the file"
        if mark.reader_check(row["query"], row["answer"], [span])[0] != "TRUE":
            return None, "reader check failed"
        names = names_in(row["answer"] + " " + span["text"], notes.get(sec["text"], []), common)
        return {"id": f"p{k:04d}", "query": row["query"], "answer": row["answer"], "persona": row.get("persona", ""),
                "doc": sec["doc"], "sec_start": sec["start"], "span": span, "names": names}, "proven"
    done = list((pool.map if pool else map)(one, range(len(rows))))
    return [p for p, _ in done if p], [o for _, o in done]


# ---------- stage 4: links ----------

def exact_chains(pool_rows):
    """Question 1's answer names something that question 2, on another page, asks about. Question 1 must not name it itself
    (it is what question 1 finds), and question 2's answer must be more than the name. Returns (a, b, name) triples."""
    out = []
    for a in pool_rows:
        found = 0
        for n in a["names"]:
            if has(n, a["query"]):
                continue
            for b in pool_rows:
                if found >= CHAIN_PER_ANSWER:
                    break
                if b["doc"] != a["doc"] and has(n, b["query"]) and b["answer"].strip(" .`*").lower() != n.lower():
                    out.append((a, b, n))
                    found += 1
    return out


def nearest(vectors_from, vectors_to, top, allowed):
    """For each row of vectors_from, the indexes of the closest rows of vectors_to that allowed(i, j) lets through."""
    sims = vectors_from @ vectors_to.T
    return [[int(j) for j in sims[i].argsort()[::-1] if allowed(i, int(j))][:top] for i in range(len(vectors_from))]


class Link(BaseModel):
    yes: bool
    quote: str


# Every link is judged with the passages, not only the one-page questions and their short answers: judged without them, a piece
# 'Body' fitted 'make request bodies optional' and two pages were chained by the shared name of the documents' main subject
# (DECISIONS 2026-11-05). The words are generic: any documents, not only technical ones.
SAME_THING = P / "compose_same_thing_v1.txt"
# The one door every fact of a spread key enters by (DECISIONS 2026-11-06). The quote holds everything the part says: a part
# written from the whole passage but proven on a few quoted words failed the reader check in 25 of 29 sections traced (2026-11-05).
# Every part, not one: a summary section with four pieces of advice gave one ('a real part'). No signposts and no diagram lines:
# 'follow the Stream JSON Lines tutorial' and a cut flowchart entered keys by the second door, which had neither rule.
# Parts are what the question asks for, not every fact: asked for 'every part, one fact each', the reader gave 38 facts for 'ways
# to stream data', most of them details of one way, and 6 of 8 sample questions were rejected as too scattered (sample A, 2026-11-07).
PARTS_OF_QUESTION = P / "compose_parts_v1.txt"
PARTS_KNOWN, PARTS_BEYOND = P / "compose_parts_known_v1.txt", P / "compose_parts_beyond_v1.txt"   # when facts are already in the key
FULLER = P / "compose_fuller_v1.txt"
ONE_TASK = P / "compose_one_task_v1.txt"
ONE_PART = P / "compose_one_part_v1.txt"              # the question as the reader check sees it for one part of the answer
REPEATED_ANSWERS = P / "compose_repeated_answers_v1.txt"


def where(doc, start, corpus):
    """What every reader of a document knows about a passage: which document it is in and the headings above it. Many passages
    never repeat their subject (a census paragraph 'There were 158,349 households' under the article 'Fresno'; a policy line
    'Employees may take 10 days' under 'Sick leave'), so judged alone their fact can't be tied to anything (comparison sample,
    DECISIONS 2026-11-07). Retrieval benchmarks pair passages with their document title the same way (DPR, arXiv 2004.04906).
    Any format: the file name is the title when there is no heading. Shown to the judges only; keys stay the passage text."""
    title = re.sub(r"_+", " ", Path(doc).stem).strip()
    text = corpus.get(doc, "")
    line = text.find("\n", start)
    trail = heading_trail(text, len(text) if line < 0 else line) if text else ""
    return f"Document: {title}" + (f" | Headings: {trail}" if trail else "")


def labelled(s, corpus):
    """A passage or span with its document and headings above it, for a judge's prompt only, never for a key."""
    return {**s, "text": f"[{where(s['doc'], s['start'], corpus)}]\n{s['text']}"}


def squash(text):
    return " ".join(text.split())


def quoted(quote, text):
    """The model's quote really is in the text (spacing aside), and is more than a word or two."""
    q = squash(quote)
    return len(q.split()) >= 2 and q in squash(text)


def confirm_chain(a, b, name, ask, system, pa, pb):
    """Sonnet confirms a link with both passages, and with the words in question 2 that stand for the thing; they must be in
    question 2 exactly."""
    r = ask(system, fill(SAME_THING, pa=pa, q1=a["query"], name=name or a["answer"], answer=a["answer"], pb=pb, query=b["query"]), Link)
    return r.quote.strip() if r and r.yes and r.quote.strip() and r.quote.strip() in b["query"] else ""


class Part(BaseModel):
    quote: str
    fact: str


class Parts(BaseModel):
    parts: list[Part]


class Fuller(BaseModel):
    quote: str


def confirm(query, fact, span, sec, corpus, mark):
    """The careful reader finds the fact TRUE from the quote alone; if not, the quote is asked for once more in full from its own
    section ('Now go to /docs' without the next sentence saying what is there was refused, sample A, 2026-11-07) and the wider
    quote, which must contain the first, is judged again. Returns the span that proves the fact, or None."""
    ask = fill(ONE_PART, query=query)
    if mark.reader_check(ask, fact, [labelled(span, corpus)])[0] == "TRUE":
        return span
    r = mark.ask(mark.READER_STANDARD, fill(FULLER, query=query, fact=fact, quote=span["text"], passage=sec["text"],
                                            place=where(sec["doc"], sec["start"], corpus)), Fuller)
    wide = mark.span_at(sec, r.quote, corpus) if r and r.quote.strip() else None
    if wide and wide["start"] <= span["start"] and wide["end"] >= span["end"] and wide != span \
            and mark.reader_check(ask, fact, [labelled(wide, corpus)])[0] == "TRUE":
        return wide
    return None


def prove_section(query, sec, corpus, mark, known=(), check=True):
    """The one door: every part of the answer this section states, each proven: the exact quote is in the file and the careful
    reader finds the fact TRUE from it (confirm). known: facts already in the key, so only further parts are given. Each part
    is {fact, span, doc, sec_start}. check=False leaves the reader check to the caller, which first drops repeats."""
    listed = "".join(f"{i}. {f}\n" for i, f in enumerate(known, 1))
    r = mark.ask(mark.READER_STANDARD, fill(
        PARTS_OF_QUESTION, query=query, passage=sec["text"], place=where(sec["doc"], sec["start"], corpus),
        known=fill(PARTS_KNOWN, facts=listed) if known else "",
        beyond=prompts.text(PARTS_BEYOND) if known else ""), Parts)
    out = []
    for p in (r.parts if r else []):
        span = mark.span_at(sec, p.quote, corpus) if p.fact.strip() else None
        span = confirm(query, p.fact, span, sec, corpus, mark) if span and check else span
        if span:
            out.append({"fact": p.fact.strip(), "span": span, "doc": sec["doc"], "sec_start": sec["start"]})
    return out


def confirmed(query, found, secs, corpus, pool, mark):
    """Found parts that pass confirm, each with the span that proves it."""
    def one(p):
        sec = next(s for s in secs if s["doc"] == p["doc"] and s["start"] == p["sec_start"])
        span = confirm(query, p["fact"], p["span"], sec, corpus, mark)
        return {**p, "span": span} if span else None
    return [p for p in pool.map(one, found) if p]


def prove_parts(plan, secs, corpus, mark, pool):
    """Each section the planner chose states its own parts of the planned question, through the one door. Sections that give
    no part are left out."""
    by_text = {s["text"]: s for s in secs}

    def one(sec):
        return [{"query": plan["need"], "answer": p["fact"], "persona": plan["persona"], "doc": p["doc"], "sec_start": p["sec_start"],
                 "span": p["span"], "names": []} for p in prove_section(plan["need"], sec, corpus, mark)] if sec else []
    return [p for ps in pool.map(one, [by_text.get(t) for t in plan["contexts"]]) for p in ps]


class Use(BaseModel):
    letter: str
    quote: str


class Uses(BaseModel):
    kept: list[Use]


def one_task(need, picked, passages, ask, system):
    """The chosen pieces, read together: only those whose passage this person would really use, with a quote found in it."""
    listed = "\n\n".join(f"Passage {chr(65 + i)}:\n{p}" for i, p in enumerate(passages))
    r = ask(system, fill(ONE_TASK, need=need, passages=listed), Uses)
    keep = set()
    for u in (r.kept if r else []):
        i = ord((u.letter.strip().upper() or "?")[0]) - 65
        if 0 <= i < len(passages) and quoted(u.quote, passages[i]):
            keep.add(i)
    return [c for i, c in enumerate(picked) if i in keep]


class Repeats(BaseModel):
    numbers: list[int]


def section_key(c):
    return c["doc"], c.get("sec_start")


def pick_pieces(need, candidates, ask, system):
    """Confirmed pieces for one need: repeats of the same fact dropped, every part of at most MAX_PIECES sections (a section
    may give several), the sections from at least two files."""
    if len(candidates) > 1:
        listed = "\n".join(f"{i}. {c['answer']} ({c['span']['text'][:200]})" for i, c in enumerate(candidates, 1))
        r = ask(system, fill(REPEATED_ANSWERS, need=need, answers=listed), Repeats)
        candidates = [c for i, c in enumerate(candidates, 1) if not r or i not in r.numbers]
    keys = list(dict.fromkeys(section_key(c) for c in candidates))
    seen = set()
    first = [k for k in keys if not (k[0] in seen or seen.add(k[0]))]                     # one section per file first, then the rest
    chosen = (first + [k for k in keys if k not in first])[:MAX_PIECES]
    picked = [c for k in chosen for c in candidates if section_key(c) == k]
    return picked if len({c["doc"] for c in picked}) >= MIN_PIECES else []


# ---------- stage 5: composing (the writer model) ----------

class Composed(BaseModel):
    skip: bool
    query: str
    description: str


CHAIN = P / "compose_chain_v1.txt"                    # the writer's instruction for one chain, with the worked examples drawn for it
CHAIN_MATERIAL = P / "compose_chain_material_v1.txt"


def length_rule():
    return ", ".join(fill(LENGTH_RULE, name=name, words=words) for name, (_, words) in LENGTHS.items())


# ---------- stage 6: the full checks ----------

WHOLE = P / "compose_whole_v1.txt"
REPEATED_FACTS = P / "compose_repeated_facts_v1.txt"


def one_page_whole(q, answer, secs, corpus, pool, mark):
    """The page that alone gives the whole expected answer, or None. Compared item by item with the full answer and confirmed
    by the reader check on that quote alone: 'does one section answer it?' asked loosely rejected 3 of Kanwal's 5 real multi-page
    questions, a page with some of the items looking complete; the review then found 2 kept rows one page answered fully
    (DECISIONS 2026-11-05)."""
    high, middle = mark.jev_bands(q["query"], secs)

    def judge(sec):
        r = mark.ask(mark.READER_STANDARD, fill(WHOLE, query=q["query"], answer=answer, doc=sec["doc"], passage=sec["text"]), Link)
        span = mark.span_at(sec, r.quote, corpus) if r and r.yes and r.quote.strip() else None
        return span if span and mark.reader_check(q["query"], answer, [labelled(span, corpus)])[0] == "TRUE" else None
    return next((s for s in pool.map(judge, high + middle) if s), None)


def grow_key(q, pieces, home, secs, corpus, pool, mark):
    """Every further part the question asks for, wherever it is, enters through the one door (prove_section). The pieces' own
    sections are read too: the async page's 'if you just don't know, use normal def' sat in a section already in the key, which
    the old search skipped, and the old check for leftovers there added one item at most (DECISIONS 2026-11-06). pieces are
    {fact, span}. Returns (pieces, added), or (None, count) when too many are missing to mark whole."""
    high, middle = mark.jev_bands(q["query"], secs)
    read = list({(s["doc"], s["start"]): s for s in list(home) + high + middle}.values())
    known = [p["fact"] for p in pieces]
    have = {p["span"]["text"] for p in pieces}
    found = [p for ps in pool.map(lambda s: prove_section(q["query"], s, corpus, mark, known, check=False), read) for p in ps
             if p["span"]["text"] not in have]
    if found:          # the same new fact from two pages is one piece; the other page comes back as its copy in find_copies
        numbered = "\n".join(f"{i}. {f}" for i, f in enumerate(known + [p["fact"] for p in found], 1))
        r = mark.ask(mark.READER_STANDARD, fill(REPEATED_FACTS, query=q["query"], facts=numbered), Repeats)
        # by item, not by sentence: 'WebSockets with FastAPI' and 'send data over a WebSocket' counted as two (sample A)
        found = [p for i, p in enumerate(found, len(known) + 1) if not r or i not in r.numbers]
    found = confirmed(q["query"], found, secs, corpus, pool, mark)    # after repeats are dropped: 227 checks in sample A, most wasted
    if len(found) > mark.MAX_EXTRA:
        return None, len(found)
    return pieces + found, len(found)


# ---------- comparison keys: places per fact, scope, trimmed spans (DECISIONS 2026-11-07) ----------

COPY_TOP = 20          # sections judged per fact, the best JEV scores with no cut-off: scored against the whole question, a
                       # section about one of the two things fell under the 0.7 band and 1 to 3 sections were judged
TRIM_FROM = 200        # spans this long are cut to the fewest sentences that still prove the fact
SENTENCE = re.compile(r"(?<=[.!?])\s+(?=\S)")

SAME_FACT = P / "compose_same_fact_v1.txt"
SCOPE = P / "compose_scope_v1.txt"


class Seen(BaseModel):
    states: bool
    quote: str
    other: bool
    other_quote: str


def fact_copies(q, pieces, secs, corpus, pool, mark):
    """For each piece, the places that state its fact and the places that give another value for the same point. Sections are
    scored by JEV against the piece's own fact, not the whole question, and the best COPY_TOP are judged by Sonnet with no
    cut-off, plus the piece's own section. Returns (copies per piece, other values per piece)."""
    copies, others = [], []
    for p in pieces:
        scores = mark.help_scores(p["fact"], secs)
        ranked = [i for _, i in sorted(((s, i) for i, s in enumerate(scores)), key=lambda x: -x[0])][:COPY_TOP]
        own = next((s for s in secs if s["doc"] == p["span"]["doc"] and s["start"] <= p["span"]["start"] < s["end"]), None)
        read = list({(s["doc"], s["start"]): s for s in ([own] if own else []) + [secs[i] for i in ranked]}.values())

        def judge(sec):
            return sec, mark.ask(mark.READER_STANDARD, fill(SAME_FACT, fact=p["fact"], passage=sec["text"],
                                                            place=where(sec["doc"], sec["start"], corpus)), Seen)
        found, other = [], []
        for sec, r in pool.map(judge, read):
            if r and r.states:
                s = mark.span_at(sec, r.quote, corpus)
                if s and s["text"] != p["span"]["text"] and s not in found:
                    found.append(s)
            if r and r.other and r.other_quote.strip():
                s = mark.span_at(sec, r.other_quote, corpus)
                if s:
                    other.append(s)
        trace.record("fact copies", fact=p["fact"], judged=[(s["doc"], s["start"]) for s in read], found=len(found), other_values=len(other))
        copies.append(found[:mark.MAX_COPIES])
        others.append(other)
    return copies, others


MAX_PER_DOC = 3        # comparison rows one document may take part in: Fresno was in 8 of 17 kept rows (review, 2026-11-07)


def variety(rows):
    """Comparison rows in the order checked: one per pair of documents, at most MAX_PER_DOC per document, so a few documents
    don't fill the set. Returns (kept rows, [(dropped row, reason)])."""
    from collections import Counter
    pairs, per_doc, out, dropped = set(), Counter(), [], []
    for r in rows:
        if r["kind"] != "comparison":
            out.append(r)
            continue
        docs = tuple(sorted({next(g["doc"] for g in r["gold"] if g["piece"] == k) for k in {g["piece"] for g in r["gold"]}}))
        busy = [d for d in docs if per_doc[d] >= MAX_PER_DOC]
        if docs in pairs:
            dropped.append((r, f"variety: the same two documents again ({' + '.join(docs)})"))
        elif busy:
            dropped.append((r, f"variety: {busy[0]} already in {MAX_PER_DOC} rows"))
        else:
            pairs.add(docs)
            per_doc.update(docs)
            out.append(r)
    return out, dropped


def scoped(q, fact, other, mark):
    """When the documents give another value for the same point, the question must say which one it asks about."""
    if not other:
        return True
    r = mark.ask(mark.READER_STANDARD, fill(SCOPE, query=q["query"], fact=fact, other=" | ".join(s["text"] for s in other)), Link)
    return bool(r and r.yes)


def trim(span, fact, query, corpus, mark):
    """A long span cut to the fewest consecutive sentences (one, then two) that still prove its fact, so a chunk holding half of a
    long paragraph without the fact can't count as finding it (review: a 458-character span whose fact was its last 35)."""
    text = span["text"]
    if len(text) < TRIM_FROM:
        return span
    cuts = [0] + [m.end() for m in SENTENCE.finditer(text)] + [len(text)]
    sentences = list(zip(cuts, cuts[1:]))
    for size in (1, 2):
        for i in range(len(sentences) - size + 1):
            a, b = sentences[i][0], sentences[i + size - 1][1]
            part = text[a:b].strip()
            if not part or part == text.strip():
                continue
            at = span["start"] + a + (len(text[a:b]) - len(text[a:b].lstrip()))
            cand = {"doc": span["doc"], "start": at, "end": at + len(part), "text": part}
            if mark.reader_check(fill(ONE_PART, query=query), fact, [labelled(cand, corpus)])[0] == "TRUE":
                trace.record("span trimmed", fact=fact, before=len(text), after=len(part))
                return cand
    return span


class Same(BaseModel):
    number: int
    same_as: int


class Sames(BaseModel):
    pairs: list[Same]


SAME_AS = P / "compose_same_as_v1.txt"
DESCRIPTION_FITS = P / "compose_description_fits_v1.txt"
TAG = ""            # prefix for a run's files (--tag), so a test run keeps the other runs' files
READ_ONCE = False   # version B (DECISIONS 2026-11-06): each section read once, facts matched without re-reading; a setting until tested


def read_once(q, pieces, home, secs, corpus, pool, mark):
    """Version B of growing the key and finding places. Each section is read once for every fact it states that answers the
    question (one call each, instead of up to three). The facts are then matched to the pieces in one call on the sentences
    alone. A fact matching a piece gives it a place; a fact matching none is a new piece if the careful reader finds it TRUE
    from its quote. Returns (pieces, added, cover, note): each piece gains 'places' (spans to confirm as copies); cover maps a
    section to the piece numbers its facts give, so a page giving every piece is found without asking again. (None, count, ...)
    when too many are missing to mark whole."""
    high, middle = mark.jev_bands(q["query"], secs)
    read = list({(s["doc"], s["start"]): s for s in list(home) + high + middle}.values())
    found = [p for ps in pool.map(lambda s: prove_section(q["query"], s, corpus, mark, check=False), read) for p in ps]
    n, facts = len(pieces), [p["fact"] for p in pieces] + [f["fact"] for f in found]
    root = list(range(len(facts)))

    def top(i):
        while root[i] != i:
            i = root[i]
        return i
    if found:
        numbered = "\n".join(f"{i}. {f}" for i, f in enumerate(facts, 1))
        r = mark.ask(mark.READER_STANDARD, fill(SAME_AS, query=q["query"], facts=numbered, n=n), Sames)
        for s in sorted(r.pairs if r else [], key=lambda s: s.number):
            if n < s.number <= len(facts) and 1 <= s.same_as < s.number:
                root[s.number - 1] = top(s.same_as - 1)
    new = [i for i in range(n, len(facts)) if top(i) == i]
    proven = confirmed(q["query"], [{**found[i - n], "i": i} for i in new], secs, corpus, pool, mark)
    for p in proven:
        found[p["i"] - n] = {**found[p["i"] - n], "span": p["span"]}
    new = [p["i"] for p in proven]
    if len(new) > mark.MAX_EXTRA:
        return None, len(new), {}, ""
    ids = list(range(n)) + new                          # fact number -> piece number, by position in the grown key
    out = [{**p, "places": []} for p in pieces] + [{"fact": facts[i], "span": found[i - n]["span"], "places": []} for i in new]
    cover = {}
    for k, h in enumerate(home):                        # a piece's own section gives it
        cover.setdefault((h["doc"], h["start"]), set()).add(k)
    for i in range(n, len(facts)):
        t = top(i)
        if t not in ids:
            continue                                    # a new fact the reader check refused, and its repeats
        k, f = ids.index(t), found[i - n]
        cover.setdefault((f["doc"], f["sec_start"]), set()).add(k)
        if f["span"]["text"] != out[k]["span"]["text"]:
            out[k]["places"].append(f["span"])
    return out, len(new), cover, f"Read once: {len(read)} sections, {len(found)} facts stated."


def check_composed(row, secs, corpus, pool, mark):
    """One composed question to one checked row, or (None, reason). Free checks first, then the paid ones. The key starts from
    the proven pieces; a spread question then gains any item it asks for that another page gives, as list rows do in the normal
    build, and every piece's copies are found as for every other row."""
    query = row["query"].strip()
    limit = LENGTHS.get(row.get("length"), (0, 0))[1]
    if limit and len(query.split()) > limit:
        return None, "longer than its length allows"
    if row["kind"] == "chain" and has(row["name"], query):
        return None, "chain: the linking name is still in the question"
    if mark.writer_voice(query):
        return None, "writer voice in the question"
    q = {"query": query, "persona": row.get("persona", "")}
    home = [next(s for s in secs if s["doc"] == p["doc"] and s["start"] == p["sec_start"]) for p in row["pieces"]]
    spans = [p["span"] for p in row["pieces"]]
    if not mark.real_question(q):
        return None, "not a question a person would ask"
    # No 'does one section answer it?' check here: it rejected 3 of Kanwal's 5 real multi-file questions (a page listing some
    # items looked complete). The pieces are known, so the copy search below asks piece by piece, and 'one file holds every
    # piece' rejects what one page really answers (DECISIONS 2026-11-05).
    shown = [labelled(h, corpus) for h in home]          # judges see each passage's document and headings; keys do not
    if not mark.natural_pair(q, shown):
        return None, "not really several pieces: stitched together"
    if row["kind"] == "chain":
        if not mark.real_chain(q, shown):
            return None, "not a chain: the last step stands alone"
        ok, note = mark.absent(row["description"], q, secs, pool, fill(DESCRIPTION_FITS, name=row["name"]),
                               skip={(home[0]["doc"], home[0]["start"])})
        if not ok:
            return None, f"description fits something else too: {note[-60:]}"
    if row["kind"] == "comparison" and not mark.real_comparison(q, shown):
        return None, "not a comparison: two topics side by side, or one page states both"
    facts, once = None, READ_ONCE and row["kind"] == "spread"
    if row["kind"] in ("spread", "comparison"):     # every item the question asks for, wherever it is. Without it 'ways to stream
        pieces = [{"fact": p["answer"], "span": p["span"]} for p in row["pieces"]]          # data' kept 2 of 4 ways (2026-11-05)
        if row["kind"] == "comparison":             # closed: the key is the two facts and their places, nothing to grow
            added = 0
        elif once:
            pieces, added, cover, note = read_once(q, pieces, home, secs, corpus, pool, mark)
        else:
            pieces, added = grow_key(q, pieces, home, secs, corpus, pool, mark)
        if pieces is None:
            return None, f"too scattered to mark whole: {added} more items elsewhere"
        if added:
            row = {**row, "added": added}
        ids = {id(p["span"]): k for k, p in enumerate(pieces)}
        kept = mark.drop_unneeded(q, [p["span"] for p in pieces])   # always: the review found pieces the question doesn't need
        keep = [ids[id(k)] for k in kept if id(k) in ids]
        pieces = [pieces[k] for k in keep]
        if row["kind"] == "comparison":              # spans cut to the sentences that prove the fact
            pieces = [{**p, "span": trim(p["span"], p["fact"], query, corpus, mark)} for p in pieces]
        spans, facts = [p["span"] for p in pieces], [p["fact"] for p in pieces]
        home = [next(s for s in secs if s["doc"] == x["doc"] and s["start"] <= x["start"] < s["end"]) for x in spans]
    answer = mark.expected(q, [labelled(s, corpus) for s in spans])
    if mark.writer_voice(answer) or mark.says_silent(answer):
        return None, "writer voice or silence in the answer"
    verdict, why = mark.reader_check(query, answer, [labelled(s, corpus) for s in spans])
    if verdict != "TRUE":
        return None, f"reader check {verdict}: {why[:80]}"
    if once:                        # a page whose facts give every piece, found from the one reading, then confirmed
        for (doc, start), got in cover.items():
            sec = next((s for s in secs if s["doc"] == doc and s["start"] == start), None)
            if sec and set(keep) <= got and mark.reader_check(query, answer, [labelled(sec, corpus)])[0] == "TRUE":
                return None, f"one page gives the whole answer: {doc}"
        copies = [p["places"][:mark.MAX_COPIES] for p in pieces]
    elif row["kind"] in ("spread", "comparison"):
        whole = one_page_whole(q, answer, secs, corpus, pool, mark)
        if whole:
            return None, f"one page gives the whole answer: {whole['doc']}"
    if row["kind"] == "comparison":                  # places searched per fact; another value for the point needs a scope
        copies, others = fact_copies(q, pieces, secs, corpus, pool, mark)
        for p, other in zip(pieces, others):
            if not scoped(q, p["fact"], other, mark):
                return None, f"no scope: another value for the point in {other[0]['doc']}"
        note = f"Places searched per fact: {sum(map(len, copies))} copies."
    elif not once:
        copies, note = mark.find_copies(q, spans, home, secs, corpus, pool, facts=facts)  # asked for the fact, not one page's words
    copies = [mark.piece_copies(q, s, c, pool, secs, answer, fact=f) for s, c, f in zip(spans, copies, facts or [None] * len(spans))]
    gold = mark.dedupe([{**g, "piece": i} for i, (s, extra) in enumerate(zip(spans, copies), 1) for g in [s] + extra])
    kind = {"chain": "chained", "comparison": "comparison"}.get(row["kind"], "list")
    out = {"question": query, "source": "ragas-written", "kind": kind, "tags": [],
           "evidence": [], "persona": row.get("persona", ""), "type": "lookup", "gold": gold, "gold_mode": "all",
           "reference_answer": gold[0]["text"], "expected_answer": answer,
           "note": note + (f" {row['added']} further items found elsewhere joined the key." if row.get("added") else "")}
    if len({g["piece"] for g in gold}) < 2:
        return None, "pieces collapsed into one"
    if not mark.spread_out(out):
        return None, "one file holds every piece"
    return out, "kept"


# ---------- confirmation questions (DECISIONS 2026-11-09, "Nested referee and confirmation checks agreed") ----------

CONTRADICTS_CLAIM = P / "compose_contradicts_claim_v1.txt"
prompts.text(CONTRADICTS_CLAIM)                      # read at import, so a missing or broken file stops the run before any call


class Contradiction(BaseModel):
    contradicts: bool
    quote: str


def exact_span(g, corpus):
    """A key span whose text is exactly the file's text at its positions."""
    text = g.get("text") or ""
    return bool(text.strip()) and corpus.get(g.get("doc"), "")[g.get("start", 0):g.get("end", 0)] == text


def contradicting_quote(claim, span, corpus, mark):
    """Sonnet reads one quoted span against the claim; the words it says contradict the claim must be in the span (spacing
    aside). Returns those words, or '' when the span does not contradict it or the quote is not in the span."""
    r = mark.ask(mark.READER_STANDARD, fill(CONTRADICTS_CLAIM, claim=claim, passage=labelled(span, corpus)["text"]), Contradiction)
    ok = bool(r and r.contradicts and r.quote.strip() and quoted(r.quote, span["text"]))
    trace.record("confirmation: contradiction", claim=claim, doc=span["doc"], start=span["start"],
                 contradicts=bool(r and r.contradicts), quote=r.quote if r else "", quote_in_span=ok)
    return r.quote.strip() if ok else ""


def confirmation_key(row, corpus, mark):
    """The key of a confirmation question must be accurate (DECISIONS 2026-11-09). Free checks first: each half of the claim is
    its own needed piece with at least one exact quote (two or more pieces, gold_mode all), and the expected answer opens with
    Yes or No. A No then needs a quote that contradicts the claim, never silence: each span of the key (copies included, since
    they are worded differently) is read in key order until one does. The claim is the question as asked. Returns (ok, reason
    or note)."""
    gold = row["gold"]
    pieces = sorted({g.get("piece") for g in gold if g.get("piece") is not None})
    if row.get("gold_mode") != "all" or len(pieces) < 2 or any(not any(exact_span(g, corpus) for g in gold if g.get("piece") == k)
                                                               for k in pieces):
        return False, "confirmation: a half of the claim has no proven piece"
    said = confirmation.verdict(row["expected_answer"])
    if said is None:
        return False, "confirmation: answer is not a yes or no"
    if said == "Yes":
        return True, "Confirmation question: Yes."
    for k in pieces:
        for span in [g for g in gold if g.get("piece") == k and exact_span(g, corpus)]:
            words = contradicting_quote(row["question"], span, corpus, mark)
            if words:
                return True, f"Confirmation question: No, contradicted by piece {k}: {words!r}."
    return False, "confirmation: a No without a quote that contradicts the claim"


def check_row(row, secs, corpus, pool, mark):
    """A composed row to a checked row, or (None, reason). A comparison first goes through the wording gate (wording.py): JEV is
    cheap, so a question that gives away its options or asks two in one is dropped before any paid check, and counted under its
    reason. A kept comparison's note carries every angle's answer; a dropped one's answers are in the trace. A comparison the
    gate's referee calls a confirmation question is tagged "confirmation" and kept only if its key passes confirmation_key."""
    if row["kind"] != "comparison":
        return check_composed(row, secs, corpus, pool, mark)
    ok, why, result = wording.gate(row["query"].strip(), mark.jev)
    with mark.counting:
        mark.usage["jev_calls"] += result["calls"]
        mark.usage["jev_in"] += result["tokens"]
        if result["error"]:
            mark.failures["wording " + result["error"].split(":")[0]] += 1
    if not ok:
        return None, why
    built, why = check_composed(row, secs, corpus, pool, mark)
    if not built:
        return None, why
    built = {**built, "note": f"{built['note']} {wording.summary(result)}"}
    if result["confirmation"]["answer"] == "none":       # no reply: the stricter key checks could be skipped unseen, so reject
        return None, "confirmation: not decided whether it is a confirmation question"
    if wording.tagged(result):
        ok, said = confirmation_key(built, corpus, mark)
        if not ok:
            return None, said
        built = {**built, "tags": built["tags"] + [confirmation.TAG], "note": f"{built['note']} {said}"}
    return built, why


def check_rows(rows, one, rows_pool, spent=lambda: 0.0):
    """Every row through `one`, in order. Returns (kept rows, log): each row's outcome is logged and traced, so a rejected row is
    counted under its reason, never dropped unseen."""
    kept, log = [], []
    for row, (built, why) in zip(rows, rows_pool.map(one, rows)):
        log.append({"recipe": f"composed-{row['kind']}", "outcome": why, "question": row["query"]})
        trace.record("row outcome", kind=row["kind"], question=row["query"], outcome=why)
        print(f"{row['kind']:7} {why[:70]:70} {row['query'][:60]}  ${spent():.2f}", flush=True)
        if built:
            kept.append(built)
    return kept, log


# ---------- commands ----------

def load(name):
    path = WORK / name
    return [json.loads(line) for line in open(path, encoding="utf-8")] if path.exists() else []


def save(name, rows):
    (WORK / name).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def setup(command="compose"):
    import anthropic
    from evaluation.writer import mark
    from evaluation.writer.generate import load_env
    from typesafe_sdk import TypeSafeClient
    load_env()
    mark.client, mark.jev = anthropic.Anthropic(max_retries=8), TypeSafeClient()
    print("trace:", trace.start(WORK, command))
    return mark


def section_notes():
    """The read step's names for each section, by its text."""
    g = json.loads((WORK / "graph.json").read_text(encoding="utf-8"))
    return {n["properties"]["page_content"]: [str(x) for x in n["properties"].get("entities") or []] for n in g["nodes"]}


def cmd_prove(a):
    mark = setup("prove")
    corpus, secs = mark.load_corpus()
    notes = section_notes()
    common = hubs({n for v in notes.values() for n in v}, [s["text"] for s in secs])
    rows = load(a.infile)
    with ThreadPoolExecutor(16) as pool:
        proven, outcomes = prove(rows, secs, corpus, notes, common, mark, pool, over=lambda: mark.spent() >= a.budget)
    save("pool.jsonl", proven)
    from collections import Counter
    print(Counter(outcomes), f"with names {sum(bool(p['names']) for p in proven)}; ${mark.spent():.2f}")


def home_of(p, secs):
    """The section a pool question was written from."""
    return next(s for s in secs if s["doc"] == p["doc"] and s["start"] == p["sec_start"])


SAME_ASK = P / "compose_same_ask_v1.txt"


def distinct(plans, vectors, ask, system):
    """Planned questions, each asked once: groups overlap, and 'What are my options for streaming data…' came back as 'What are
    the different ways to stream data…' (2026-11-05). Close pairs by meaning are judged; the earlier one is kept."""
    kept = []
    for i, p in enumerate(plans):
        close = [j for j in kept if float(vectors[i] @ vectors[j]) >= SAME_SIM]
        if not any((r := ask(system, fill(SAME_ASK, a=plans[j]["need"], b=p["need"]), Link)) and r.yes for j in close):
            kept.append(i)
    return [plans[i] for i in kept]


def spread_links(plans, secs, corpus, mark, pool, over=lambda: False):
    """For each planned question: its parts proven section by section, repeats dropped, then the passages read together and only
    those this person would really use kept, from at least two files. Returns (links, outcomes)."""
    links, outcomes = [], []
    for plan in plans:
        if over():
            outcomes.append("not checked: budget reached")
            continue
        parts = prove_parts(plan, secs, corpus, mark, pool)
        picked = pick_pieces(plan["need"], parts, mark.ask, mark.READER_STANDARD)
        if picked:                                      # read together once per section, not once per part
            homes = list({section_key(p): p for p in picked}.values())
            used = {section_key(h) for h in one_task(plan["need"], homes, [labelled(home_of(h, secs), corpus)["text"] for h in homes], mark.ask,
                                                     mark.READER_STANDARD)}
            picked = [p for p in picked if section_key(p) in used]
        if len({c["doc"] for c in picked}) < MIN_PIECES:
            outcomes.append(f"parts proven in fewer than two files ({len(parts)} parts)")
            continue
        links.append({"kind": plan.get("shape", "spread"), "persona": plan["persona"], "need": plan["need"], "pieces": picked})
        outcomes.append("linked")
    for plan, o in zip(plans, outcomes):
        trace.record("planned question outcome", question=plan["need"], outcome=o)
    return links, outcomes


def cmd_link(a):
    from collections import Counter

    from sentence_transformers import SentenceTransformer
    mark = setup("link")
    corpus, secs = mark.load_corpus()
    common = hubs({n for v in section_notes().values() for n in v}, [s["text"] for s in secs])
    pool_rows = load("pool.jsonl")
    passage = lambda p: home_of(p, secs)["text"]
    model = SentenceTransformer(EMBEDDER)
    ans = model.encode([p["answer"] for p in pool_rows], normalize_embeddings=True)
    qs = model.encode([p["query"] for p in pool_rows], normalize_embeddings=True)
    exact = [] if a.no_chains else exact_chains(pool_rows)
    seen = {(x["id"], y["id"]) for x, y, _ in exact}
    named = [] if a.no_chains else [i for i, p in enumerate(pool_rows) if p["names"]]
    near = nearest(ans[named], qs, LINK_TOP, lambda i, j: pool_rows[j]["doc"] != pool_rows[named[i]]["doc"]
                   and (pool_rows[named[i]]["id"], pool_rows[j]["id"]) not in seen) if named else []
    meaning = [(pool_rows[named[i]], pool_rows[j], "") for i, js in enumerate(near) for j in js]
    links, why = [], Counter()
    with ThreadPoolExecutor(16) as pool:
        words = list(pool.map(lambda t: "" if mark.spent() >= a.budget else
                              confirm_chain(t[0], t[1], t[2], mark.ask, mark.READER_STANDARD, passage(t[0]), passage(t[1])), exact + meaning))
        for (x, y, n), w in zip(exact + meaning, words):
            trace.record("chain candidate", question_1=x["query"], answer_1=x["answer"], question_2=y["query"], words=w)
            if not w:
                why["chain not confirmed"] += 1
            elif any(squash(w).lower() == h.lower() for h in common):       # the documents' main subject: never needs a lookup
                why["chain on a name found everywhere"] += 1
            else:
                links.append({"kind": "chain", "persona": y["persona"], "name": n or w, "words": w, "pieces": [x, y]})
                why["chain confirmed"] += 1
        planned = [p for p in load(a.plans) if p["shape"] in ("spread", "comparison")]
        needs = distinct(planned, model.encode([p["need"] for p in planned], normalize_embeddings=True), mark.ask, mark.READER_STANDARD)
        why["need: asked already"] += len(planned) - len(needs)
        spread, outcomes = spread_links(needs, secs, corpus, mark, pool, over=lambda: mark.spent() >= a.budget)
    links += spread
    why.update(f"need: {o}" for o in outcomes)
    save(TAG + "links.jsonl", links)
    print(f"chains shortlisted: {len(exact)} by exact name, {len(meaning)} by meaning; needs {len(needs)}; ${mark.spent():.2f}")
    print(dict(why), Counter((l["kind"], len(l["pieces"])) for l in links))


def compose_inputs(link, rng):
    """What the writer is shown for one link, and the length drawn for it (two-part questions are medium or long)."""
    from evaluation.writer.generate import ALL_PERSONAS
    persona = ALL_PERSONAS.get(link["persona"])
    who = f"{persona.name}: {persona.role_description}" if persona else link["persona"]
    length = rng.choices(["medium", "long"], [LENGTHS["medium"][0], LENGTHS["long"][0]])[0]
    q1, q2 = link["pieces"]
    text = fill(CHAIN_MATERIAL, q1=q1["query"], a1=q1["answer"], s1=q1["span"]["text"], q2=q2["query"], a2=q2["answer"],
                s2=q2["span"]["text"], words=link["words"])
    return who, length, text


class ComposeInput(BaseModel):
    persona: str
    material: str
    query_length: str


def compose_prompt(shown):
    """The writer's instruction for one chain, with the worked examples drawn for it (examples.py)."""
    from ragas.prompt import PydanticPrompt

    class Compose(PydanticPrompt[ComposeInput, Composed]):
        input_model = ComposeInput
        output_model = Composed
    p = Compose()
    p.instruction = fill(CHAIN, lengths=length_rule(), examples=shown)
    p.examples = []
    return p


async def write_all(links, llm, rng):
    """Chains are worded by the writer. A spread question was already written by the planner and its parts proven for it, so it
    is kept as written."""
    from evaluation.writer import examples
    gate = asyncio.Semaphore(16)
    drawn = [(compose_inputs(link, rng), examples.pick("chain", rng)) if link["kind"] == "chain" else (None, None) for link in links]

    async def one(link, inputs, shown):
        if link["kind"] != "chain":
            return {**link, "length": "", "skip": False, "query": link["need"], "description": ""}
        who, length, text = inputs
        async with gate:
            try:
                r = await compose_prompt(shown).generate(llm=llm, data=ComposeInput(persona=who, material=text,
                                                                                                  query_length=length))
            except Exception as e:
                return {**link, "failed": True, "why": f"{type(e).__name__}: {str(e)[:160]}"}
        return {**link, "length": length, "skip": r.skip, "query": r.query, "description": r.description}
    return await asyncio.gather(*[one(link, i, s) for link, (i, s) in zip(links, drawn)])


def cmd_write(a):
    from evaluation.writer.generate import WRITER, WriterLLM, load_env, usage
    load_env()
    print("trace:", trace.start(WORK, "write"))
    rows = asyncio.run(write_all(load(TAG + "links.jsonl"), WriterLLM(WRITER), random.Random(42)))
    save(TAG + "composed_written.jsonl", rows)
    from collections import Counter
    print(Counter(("failed" if r.get("failed") else "skip" if r.get("skip") else "written", r["kind"]) for r in rows), json.dumps(usage))


def cmd_check(a):
    from collections import Counter

    from evaluation import check_questions
    from evaluation.splits import assign_splits
    from evaluation.writer.settings import CORPUS, ROOT
    mark = setup("check")
    corpus, secs = mark.load_corpus()
    rows = [r for r in load(TAG + "composed_written.jsonl") if not r.get("failed") and not r.get("skip") and r.get("query")]
    with ThreadPoolExecutor(64) as pool, ThreadPoolExecutor(8) as rows_pool:
        def one(row):
            if mark.spent() >= a.budget:
                return None, "not checked: budget reached"
            return check_row(row, secs, corpus, pool, mark)
        kept, log = check_rows(rows, one, rows_pool, mark.spent)
    kept, capped = variety(kept)
    for r, why in capped:
        log.append({"recipe": f"composed-{r['kind']}", "outcome": why, "question": r["question"]})
        trace.record("row outcome", kind=r["kind"], question=r["question"], outcome=why)
    ids = [{"id": f"qw-{i:03d}", **r} for i, r in enumerate(kept, 1)]
    split = assign_splits([(r["id"], r["type"]) for r in ids])
    ids = [{**r, "split": split[r["id"]]} for r in ids]
    save(TAG + "composed.jsonl", ids)
    mark.review_page(ids, log, ROOT / "docs" / f"COMPOSED_REVIEW_{TAG}{CORPUS}.md")
    print(Counter((x["recipe"], re.sub(r":.*", "", x["outcome"])) for x in log), f"this run ${mark.spent():.2f}")
    check_questions.FILES = {str((WORK / (TAG + "composed.jsonl")).relative_to(ROOT)).replace("\\", "/"): ("qw-", CORPUS)}
    check_questions.main()


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prove")
    p.add_argument("--in", dest="infile", default="pool_written.jsonl")
    p.add_argument("--budget", type=float, required=True)
    for name in ("link", "check", "write"):
        s = sub.add_parser(name)
        s.add_argument("--tag", default="", help="prefix for this run's files, e.g. comparison_ (keeps other runs' files)")
        if name != "write":
            s.add_argument("--budget", type=float, required=True)
        if name == "link":
            s.add_argument("--plans", default="plans.jsonl")
            s.add_argument("--no-chains", action="store_true", help="planned questions only")
    a = ap.parse_args()
    global TAG
    TAG = getattr(a, "tag", "")
    {"prove": cmd_prove, "link": cmd_link, "write": cmd_write, "check": cmd_check}[a.cmd](a)
    trace.record("prompt files", files=prompts.loaded())


if __name__ == "__main__":
    main()
