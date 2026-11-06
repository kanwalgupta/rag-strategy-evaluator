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

from evaluation.writer import trace
from evaluation.writer.settings import LENGTHS, WORK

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
SAME_THING = ("Passage A:\n{pa}\n\nQuestion 1: {q1}\nAnswer 1, from passage A: {answer}\nThe thing answer 1 names: {name}\n\nPassage B:\n{pb}\n\n"
              "Question 2, answered by passage B: {query}\n\nDoes question 2 ask about exactly the thing answer 1 names, in the same sense "
              "and the same role as in passage A? Answer no if passage B uses the name for a different purpose or a different case, if it is "
              "only a thing of the same kind, or if the thing is the main subject of these documents, so a reader would never need answer 1 to "
              "know what is meant. If yes, quote the words in question 2 that refer to it, exactly as written there.")
# The quote holds everything the part says: a part written from the whole passage but proven on a few quoted words failed the
# reader check in 25 of 29 sections traced (DECISIONS 2026-11-05).
PART_OF_QUESTION = ("Question: {query}\n\nPassage:\n{passage}\n\nDoes this passage itself answer a real part of this question? Answer no if "
                    "it only uses the same words, covers a neighbouring topic, or only points to another page for it. If yes: quote, the exact "
                    "words of the passage that answer that part, copied character for character, as many consecutive sentences as needed and "
                    "no more; part, that part of the answer in one plain sentence that says nothing the quote does not state.")
ONE_TASK = ("A person's need: {need}\n\n{passages}\n\nThis person has this one need in one situation. Which of these passages would they "
            "really use to meet it? Leave out a passage that only mentions the same words, covers a neighbouring topic, or answers a different "
            "need. For each passage kept, give its letter and quote the words that serve the need, exactly as written.")


def squash(text):
    return " ".join(text.split())


def quoted(quote, text):
    """The model's quote really is in the text (spacing aside), and is more than a word or two."""
    q = squash(quote)
    return len(q.split()) >= 2 and q in squash(text)


def confirm_chain(a, b, name, ask, system, pa, pb):
    """Sonnet confirms a link with both passages, and with the words in question 2 that stand for the thing; they must be in
    question 2 exactly."""
    r = ask(system, SAME_THING.format(pa=pa, q1=a["query"], name=name or a["answer"], answer=a["answer"], pb=pb, query=b["query"]), Link)
    return r.quote.strip() if r and r.yes and r.quote.strip() and r.quote.strip() in b["query"] else ""


class Part(BaseModel):
    yes: bool
    quote: str
    part: str


def prove_parts(plan, secs, corpus, mark, pool):
    """Each section the planner chose states its own part of the planned question, proven like a one-page question: the exact
    quote is in the file and the careful reader finds the part TRUE from it alone. Sections that give no part are left out."""
    by_text = {s["text"]: s for s in secs}

    def one(sec):
        if not sec:
            return None
        r = mark.ask(mark.READER_STANDARD, PART_OF_QUESTION.format(query=plan["need"], passage=sec["text"]), Part)
        if not (r and r.yes and r.part.strip()):
            return None
        span = mark.span_at(sec, r.quote, corpus)
        if not span or mark.reader_check(f"{plan['need']} (one part of the answer)", r.part, [span])[0] != "TRUE":
            return None
        return {"query": plan["need"], "answer": r.part.strip(), "persona": plan["persona"], "doc": sec["doc"], "sec_start": sec["start"],
                "span": span, "names": []}
    return [p for p in pool.map(one, [by_text.get(t) for t in plan["contexts"]]) if p]


class Use(BaseModel):
    letter: str
    quote: str


class Uses(BaseModel):
    kept: list[Use]


def one_task(need, picked, passages, ask, system):
    """The chosen pieces, read together: only those whose passage this person would really use, with a quote found in it."""
    listed = "\n\n".join(f"Passage {chr(65 + i)}:\n{p}" for i, p in enumerate(passages))
    r = ask(system, ONE_TASK.format(need=need, passages=listed), Uses)
    keep = set()
    for u in (r.kept if r else []):
        i = ord((u.letter.strip().upper() or "?")[0]) - 65
        if 0 <= i < len(passages) and quoted(u.quote, passages[i]):
            keep.add(i)
    return [c for i, c in enumerate(picked) if i in keep]


class Repeats(BaseModel):
    numbers: list[int]


def pick_pieces(need, candidates, ask, system):
    """Confirmed pieces for one need: repeats of the same fact dropped, at most MAX_PIECES, from at least two files."""
    if len(candidates) > 1:
        listed = "\n".join(f"{i}. {c['answer']} ({c['span']['text'][:200]})" for i, c in enumerate(candidates, 1))
        r = ask(system, f"Need: {need}\n\nAnswers, each with the passage words it comes from:\n{listed}\n\nWhich numbered answers give the "
                "same fact as an earlier number, in any wording? Empty if none.", Repeats)
        candidates = [c for i, c in enumerate(candidates, 1) if not r or i not in r.numbers]
    seen = set()
    first = [c for c in candidates if not (c["doc"] in seen or seen.add(c["doc"]))]      # one per file first, then the rest
    picked = (first + [c for c in candidates if c not in first])[:MAX_PIECES]
    return picked if len({c["doc"] for c in picked}) >= MIN_PIECES else []


# ---------- stage 5: composing (the writer model) ----------

class Composed(BaseModel):
    skip: bool
    query: str
    description: str


CHAIN_RULE = ("You are the persona given. Rewrite question 2 so it no longer contains the words that name the thing, and describes that thing "
              "instead using only what question 1 and its answer say, so that a reader must first find answer 1 to know what is meant. Write it "
              "as this person would really ask it. One question only. description is the words in your question that stand for the thing. If "
              "question 1 gives no description that points to that thing alone, set skip to true. Never describe the main subject of "
              "all the documents, and keep the description as short as a person would say it.")


def length_rule():
    return ", ".join(f"{name} is at most {words} words" for name, (_, words) in LENGTHS.items())


# ---------- stage 6: the full checks ----------

WHOLE = ("Question: {query}\nThe full expected answer: {answer}\n\nPassage ({doc}):\n{passage}\n\nDoes this passage on its own give the whole "
         "expected answer, every item and fact in it, not only some of them? Answer no if anything in the expected answer is missing here. "
         "If yes, quote the exact consecutive words of the passage that give it.")


def one_page_whole(q, answer, secs, corpus, pool, mark):
    """The page that alone gives the whole expected answer, or None. Compared item by item with the full answer and confirmed
    by the reader check on that quote alone: 'does one section answer it?' asked loosely rejected 3 of Kanwal's 5 real multi-page
    questions, a page with some of the items looking complete; the review then found 2 kept rows one page answered fully
    (DECISIONS 2026-11-05)."""
    high, middle = mark.jev_bands(q["query"], secs)

    def judge(sec):
        r = mark.ask(mark.READER_STANDARD, WHOLE.format(query=q["query"], answer=answer, doc=sec["doc"], passage=sec["text"]), Link)
        span = mark.span_at(sec, r.quote, corpus) if r and r.yes and r.quote.strip() else None
        return span if span and mark.reader_check(q["query"], answer, [span])[0] == "TRUE" else None
    return next((s for s in pool.map(judge, high + middle) if s), None)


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
    if not mark.natural_pair(q, home):
        return None, "not really several pieces: stitched together"
    if row["kind"] == "chain":
        if not mark.real_chain(q, home):
            return None, "not a chain: the last step stands alone"
        ok, note = mark.absent(row["description"], q, secs, pool, f"Does this passage name something other than {row['name']} that this "
                               "description also fits", skip={(home[0]["doc"], home[0]["start"])})
        if not ok:
            return None, f"description fits something else too: {note[-60:]}"
    answer = mark.expected(q, spans)
    if row["kind"] == "spread":     # every item the question asks for, wherever it is: the normal build's list checks. Without
        spans, grew = mark.complete(q, answer, spans, home, corpus)        # them 'ways to stream data' kept 2 of 4 ways (2026-11-05)
        spans, added = mark.missing_pieces(q, spans, home, secs, corpus, pool)
        if spans is None:
            return None, f"too scattered to mark whole: {added} more items elsewhere"
        if added:
            row = {**row, "added": added}
        kept = mark.drop_unneeded(q, spans)      # always: the review found pieces the question doesn't need (WebSocket as 'streaming')
        if grew or added or len(kept) < len(spans):
            spans = kept
            answer = mark.expected(q, spans)
            home = [next(s for s in secs if s["doc"] == x["doc"] and s["start"] <= x["start"] < s["end"]) for x in spans]
    if mark.writer_voice(answer) or mark.says_silent(answer):
        return None, "writer voice or silence in the answer"
    verdict, why = mark.reader_check(query, answer, spans)
    if verdict != "TRUE":
        return None, f"reader check {verdict}: {why[:80]}"
    if row["kind"] == "spread":
        whole = one_page_whole(q, answer, secs, corpus, pool, mark)
        if whole:
            return None, f"one page gives the whole answer: {whole['doc']}"
    copies, note = mark.find_copies(q, spans, home, secs, corpus, pool)
    copies = [mark.piece_copies(q, s, c, pool, secs, answer) for s, c in zip(spans, copies)]
    gold = mark.dedupe([{**g, "piece": i} for i, (s, extra) in enumerate(zip(spans, copies), 1) for g in [s] + extra])
    out = {"question": query, "source": "ragas-written", "kind": "chained" if row["kind"] == "chain" else "list", "tags": [],
           "evidence": [], "persona": row.get("persona", ""), "type": "lookup", "gold": gold, "gold_mode": "all",
           "reference_answer": gold[0]["text"], "expected_answer": answer,
           "note": note + (f" {row['added']} further items found elsewhere joined the key." if row.get("added") else "")}
    if len({g["piece"] for g in gold}) < 2:
        return None, "pieces collapsed into one"
    if not mark.spread_out(out):
        return None, "one file holds every piece"
    return out, "kept"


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


SAME_ASK = ("Question 1: {a}\nQuestion 2: {b}\n\nDo these two questions ask for the same thing, so that one full answer would answer "
            "both? Quote the shared request if yes.")


def distinct(plans, vectors, ask, system):
    """Planned questions, each asked once: groups overlap, and 'What are my options for streaming data…' came back as 'What are
    the different ways to stream data…' (2026-11-05). Close pairs by meaning are judged; the earlier one is kept."""
    kept = []
    for i, p in enumerate(plans):
        close = [j for j in kept if float(vectors[i] @ vectors[j]) >= SAME_SIM]
        if not any((r := ask(system, SAME_ASK.format(a=plans[j]["need"], b=p["need"]), Link)) and r.yes for j in close):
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
        if picked:
            picked = one_task(plan["need"], picked, [home_of(p, secs)["text"] for p in picked], mark.ask, mark.READER_STANDARD)
        if len({c["doc"] for c in picked}) < MIN_PIECES:
            outcomes.append(f"parts proven in fewer than two files ({len(parts)} parts)")
            continue
        links.append({"kind": "spread", "persona": plan["persona"], "need": plan["need"], "pieces": picked})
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
    exact = exact_chains(pool_rows)
    seen = {(x["id"], y["id"]) for x, y, _ in exact}
    named = [i for i, p in enumerate(pool_rows) if p["names"]]
    near = nearest(ans[named], qs, LINK_TOP, lambda i, j: pool_rows[j]["doc"] != pool_rows[named[i]]["doc"]
                   and (pool_rows[named[i]]["id"], pool_rows[j]["id"]) not in seen)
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
        planned = [p for p in load("plans.jsonl") if p["shape"] == "spread"]
        needs = distinct(planned, model.encode([p["need"] for p in planned], normalize_embeddings=True), mark.ask, mark.READER_STANDARD)
        why["need: asked already"] += len(planned) - len(needs)
        spread, outcomes = spread_links(needs, secs, corpus, mark, pool, over=lambda: mark.spent() >= a.budget)
    links += spread
    why.update(f"need: {o}" for o in outcomes)
    save("links.jsonl", links)
    print(f"chains shortlisted: {len(exact)} by exact name, {len(meaning)} by meaning; needs {len(needs)}; ${mark.spent():.2f}")
    print(dict(why), Counter((l["kind"], len(l["pieces"])) for l in links))


def compose_inputs(link, rng):
    """What the writer is shown for one link, and the length drawn for it (two-part questions are medium or long)."""
    from evaluation.writer.generate import ALL_PERSONAS
    persona = ALL_PERSONAS.get(link["persona"])
    who = f"{persona.name}: {persona.role_description}" if persona else link["persona"]
    length = rng.choices(["medium", "long"], [LENGTHS["medium"][0], LENGTHS["long"][0]])[0]
    q1, q2 = link["pieces"]
    text = (f"Question 1: {q1['query']}\nAnswer 1: {q1['answer']}\nThe passage says: \"{q1['span']['text']}\"\n\n"
            f"Question 2: {q2['query']}\nAnswer 2: {q2['answer']}\nThe passage says: \"{q2['span']['text']}\"\n\n"
            f"The words in question 2 that name the thing: {link['words']}")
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
    p.instruction = (CHAIN_RULE + f"\nquery_length sets how long the question is: {length_rule()}. "
                     "Count the words.\n\nWorked examples, from other documents. Learn the shape a real person's question takes; take no "
                     "topic or wording from them.\n\n" + shown)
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
    rows = asyncio.run(write_all(load("links.jsonl"), WriterLLM(WRITER), random.Random(42)))
    save("composed_written.jsonl", rows)
    from collections import Counter
    print(Counter(("failed" if r.get("failed") else "skip" if r.get("skip") else "written", r["kind"]) for r in rows), json.dumps(usage))


def cmd_check(a):
    from collections import Counter

    from evaluation import check_questions
    from evaluation.splits import assign_splits
    from evaluation.writer.settings import CORPUS, ROOT
    mark = setup("check")
    corpus, secs = mark.load_corpus()
    rows = [r for r in load("composed_written.jsonl") if not r.get("failed") and not r.get("skip") and r.get("query")]
    kept, log = [], []
    with ThreadPoolExecutor(64) as pool, ThreadPoolExecutor(8) as rows_pool:
        def one(row):
            if mark.spent() >= a.budget:
                return None, "not checked: budget reached"
            return check_composed(row, secs, corpus, pool, mark)
        for row, (built, why) in zip(rows, rows_pool.map(one, rows)):
            log.append({"recipe": f"composed-{row['kind']}", "outcome": why, "question": row["query"]})
            trace.record("row outcome", kind=row["kind"], question=row["query"], outcome=why)
            print(f"{row['kind']:7} {why[:70]:70} {row['query'][:60]}  ${mark.spent():.2f}", flush=True)
            if built:
                kept.append(built)
    ids = [{"id": f"qw-{i:03d}", **r} for i, r in enumerate(kept, 1)]
    split = assign_splits([(r["id"], r["type"]) for r in ids])
    ids = [{**r, "split": split[r["id"]]} for r in ids]
    save("composed.jsonl", ids)
    mark.review_page(ids, log, ROOT / "docs" / f"COMPOSED_REVIEW_{CORPUS}.md")
    print(Counter((x["recipe"], re.sub(r":.*", "", x["outcome"])) for x in log), f"this run ${mark.spent():.2f}")
    check_questions.FILES = {str((WORK / "composed.jsonl").relative_to(ROOT)).replace("\\", "/"): ("qw-", CORPUS)}
    check_questions.main()


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prove")
    p.add_argument("--in", dest="infile", default="pool_written.jsonl")
    p.add_argument("--budget", type=float, required=True)
    for name in ("link", "check"):
        sub.add_parser(name).add_argument("--budget", type=float, required=True)
    sub.add_parser("write")
    a = ap.parse_args()
    {"prove": cmd_prove, "link": cmd_link, "write": cmd_write, "check": cmd_check}[a.cmd](a)


if __name__ == "__main__":
    main()
