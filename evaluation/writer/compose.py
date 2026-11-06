# The composer: questions that need several pages, built from proven one-page questions (DECISIONS 2026-11-05). Kanwal's design
# gives the persona, the needs and the filters; MuSiQue's gives the order: every piece is proven before it is combined.
# Any documents folder (settings.CORPUS). Needs the writer environment.
#   WRITER_CORPUS=squad python -m evaluation.writer.generate write --only pool --per-recipe 250 --out pool_written.jsonl
#   python -m evaluation.writer.compose prove --budget 3     light proof of each pool question -> pool.jsonl
#   python -m evaluation.writer.plan groups / plan            the persona's needs -> plans.jsonl (spread questions only)
#   python -m evaluation.writer.compose link --budget 2      chains between proven questions, pieces for each need -> links.jsonl
#   python -m evaluation.writer.compose write                the writer words each one -> composed_written.jsonl
#   python -m evaluation.writer.compose check --budget 8     the full checks -> composed.jsonl and docs/COMPOSED_REVIEW.md
import argparse
import asyncio
import json
import random
import re
from concurrent.futures import ThreadPoolExecutor

from pydantic import BaseModel

from evaluation.writer.settings import LENGTHS, WORK

HUB_SHARE = 0.03                                      # a name in more than 3% of sections means everything (as in the read step)
CHAIN_PER_ANSWER = 3                                  # chains kept per proven answer, so one popular name doesn't fill the set
LINK_TOP = 5                                          # closest questions in other files shortlisted per answer, by meaning
SPREAD_TOP = 10                                       # closest proven questions shortlisted per need
LINK_JEV = 0.5                                        # JEV score a shortlisted link needs before Sonnet confirms it
MIN_PIECES, MAX_PIECES = 2, 4                         # pieces per question (Kanwal agreed 2 to 4)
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


SAME_THING = ("Answer 1 names: {name}\nAnswer 1 in full: {answer}\n\nQuestion 2: {query}\n\nDoes question 2 ask about exactly the thing answer 1 "
              "names, in any wording, and not merely something with a similar name or of the same kind? If yes, quote the words in question 2 "
              "that refer to it, exactly as written there.")
PART_OF_NEED = ("A person's need: {need}\n\nQuestion: {query}\nIts answer: {answer}\n\nWould this person, with this one need, get a real part of what "
                "they need from this answer? Answer no if it is only on a related topic, or answers a different need. If yes, quote the part of "
                "the answer that serves the need.")


def confirm_chain(a, b, name, ask, system):
    """Sonnet confirms a link with the words in question 2 that stand for the thing; they must be in question 2 exactly."""
    r = ask(system, SAME_THING.format(name=name or a["answer"], answer=a["answer"], query=b["query"]), Link)
    return r.quote.strip() if r and r.yes and r.quote.strip() and r.quote.strip() in b["query"] else ""


class Repeats(BaseModel):
    numbers: list[int]


def pick_pieces(need, candidates, ask, system):
    """Confirmed pieces for one need: repeats of the same fact dropped, at most MAX_PIECES, from at least two files."""
    if len(candidates) > 1:
        listed = "\n".join(f"{i}. {c['answer']}" for i, c in enumerate(candidates, 1))
        r = ask(system, f"Need: {need}\n\nAnswers:\n{listed}\n\nWhich numbered answers give the same fact as an earlier number, in any wording? "
                "Empty if none.", Repeats)
        candidates = [c for i, c in enumerate(candidates, 1) if not r or i not in r.numbers]
    picked, docs = [], set()
    for c in sorted(candidates, key=lambda c: c["doc"] in docs):     # one per file first
        if len(picked) < MAX_PIECES:
            picked.append(c)
            docs.add(c["doc"])
    return picked if len({c["doc"] for c in picked}) >= MIN_PIECES else []


# ---------- stage 5: composing (the writer model) ----------

class Composed(BaseModel):
    skip: bool
    query: str
    description: str


CHAIN_RULE = ("You are the persona given. Rewrite question 2 so it no longer contains the words that name the thing, and describes that thing "
              "instead using only what question 1 and its answer say, so that a reader must first find answer 1 to know what is meant. Write it "
              "as this person would really ask it. One question only. description is the words in your question that stand for the thing. If "
              "question 1 gives no description that points to that thing alone, set skip to true.")
SPREAD_RULE = ("You are the persona given. Write the one question this person really asks for this need, whose full answer is all the parts "
               "given. Do not list the parts or say how many there are. One question only: never two needs joined with 'and'. Use your own "
               "words, not the answers' wording. Leave description empty. If no single natural question covers all the parts, set skip to true.")


def length_rule():
    return ", ".join(f"{name} is at most {words} words" for name, (_, words) in LENGTHS.items())


# ---------- stage 6: the full checks ----------

def check_composed(row, secs, corpus, pool, mark):
    """One composed question to one checked row, or (None, reason). Free checks first, then the paid ones. The key is the proven
    pieces, never searched for afterwards; their copies are found as for every other row."""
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
    if mark.alone_answers(q, home):
        return None, "not really several pieces: one section answers it"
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
    if mark.writer_voice(answer) or mark.says_silent(answer):
        return None, "writer voice or silence in the answer"
    verdict, why = mark.reader_check(query, answer, spans)
    if verdict != "TRUE":
        return None, f"reader check {verdict}: {why[:80]}"
    copies, note = mark.find_copies(q, spans, home, secs, corpus, pool)
    copies = [mark.piece_copies(q, s, c, pool, secs, answer) for s, c in zip(spans, copies)]
    gold = mark.dedupe([{**g, "piece": i} for i, (s, extra) in enumerate(zip(spans, copies), 1) for g in [s] + extra])
    out = {"question": query, "source": "ragas-written", "kind": "chained" if row["kind"] == "chain" else "list", "tags": [],
           "evidence": [], "persona": row.get("persona", ""), "type": "lookup", "gold": gold, "gold_mode": "all",
           "reference_answer": gold[0]["text"], "expected_answer": answer, "note": note}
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


def setup():
    import anthropic
    from evaluation.writer import mark
    from evaluation.writer.generate import load_env
    from typesafe_sdk import TypeSafeClient
    load_env()
    mark.client, mark.jev = anthropic.Anthropic(max_retries=8), TypeSafeClient()
    return mark


def section_notes():
    """The read step's names for each section, by its text."""
    g = json.loads((WORK / "graph.json").read_text(encoding="utf-8"))
    return {n["properties"]["page_content"]: [str(x) for x in n["properties"].get("entities") or []] for n in g["nodes"]}


def cmd_prove(a):
    mark = setup()
    corpus, secs = mark.load_corpus()
    notes = section_notes()
    common = hubs({n for v in notes.values() for n in v}, [s["text"] for s in secs])
    rows = load(a.infile)
    with ThreadPoolExecutor(16) as pool:
        proven, outcomes = prove(rows, secs, corpus, notes, common, mark, pool, over=lambda: mark.spent() >= a.budget)
    save("pool.jsonl", proven)
    from collections import Counter
    print(Counter(outcomes), f"with names {sum(bool(p['names']) for p in proven)}; ${mark.spent():.2f}")


def cmd_link(a):
    from collections import Counter

    from sentence_transformers import SentenceTransformer
    from typesafe_sdk import Noul

    from evaluation.writer.generate import jev_many
    mark = setup()
    pool_rows = load("pool.jsonl")
    model = SentenceTransformer(EMBEDDER)
    ans = model.encode([p["answer"] for p in pool_rows], normalize_embeddings=True)
    qs = model.encode([p["query"] for p in pool_rows], normalize_embeddings=True)
    both = model.encode([p["query"] + " " + p["answer"] for p in pool_rows], normalize_embeddings=True)
    exact = exact_chains(pool_rows)
    seen = {(x["id"], y["id"]) for x, y, _ in exact}
    named = [i for i, p in enumerate(pool_rows) if p["names"]]
    near = nearest(ans[named], qs, LINK_TOP, lambda i, j: pool_rows[j]["doc"] != pool_rows[named[i]]["doc"]
                   and (pool_rows[named[i]]["id"], pool_rows[j]["id"]) not in seen)
    meaning = [(pool_rows[named[i]], pool_rows[j]) for i, js in enumerate(near) for j in js]
    asks = Noul(instructions="Does question 2 ask about the thing answer 1 names?")
    scores = jev_many([({"answer 1": x["answer"], "question 2": y["query"]}, {"asks": asks}) for x, y in meaning])
    meaning = [(x, y, "") for (x, y), s in zip(meaning, scores) if s["asks"] >= LINK_JEV]
    links = []
    with ThreadPoolExecutor(16) as pool:
        words = list(pool.map(lambda t: confirm_chain(t[0], t[1], t[2], mark.ask, mark.READER_STANDARD), exact + meaning))
        for (x, y, n), w in zip(exact + meaning, words):
            if w and mark.spent() < a.budget:
                links.append({"kind": "chain", "persona": y["persona"], "name": n or w, "words": w, "pieces": [x, y]})
        needs = [p for p in load("plans.jsonl") if p["shape"] == "spread"]
        vecs = model.encode([p["need"] for p in needs], normalize_embeddings=True) if needs else []
        part = Noul(instructions="Does this question and its answer give a part of what the need asks for?")
        for need, js in zip(needs, nearest(vecs, both, SPREAD_TOP, lambda i, j: True) if needs else []):
            if mark.spent() >= a.budget:
                break
            cands = [pool_rows[j] for j in js]
            s = jev_many([({"need": need["need"], "question": c["query"], "answer": c["answer"]}, {"part": part}) for c in cands])
            cands = [c for c, x in zip(cands, s) if x["part"] >= LINK_JEV]
            ok = list(pool.map(lambda c: mark.ask(mark.READER_STANDARD, PART_OF_NEED.format(need=need["need"], query=c["query"],
                                                                                           answer=c["answer"]), Link), cands))
            cands = [c for c, r in zip(cands, ok) if r and r.yes]
            picked = pick_pieces(need["need"], cands, mark.ask, mark.READER_STANDARD)
            if picked:
                links.append({"kind": "spread", "persona": need["persona"], "need": need["need"], "pieces": picked})
    save("links.jsonl", links)
    print(f"chains: {len(exact)} exact and {len(meaning)} by meaning shortlisted, {sum(l['kind'] == 'chain' for l in links)} confirmed; "
          f"needs {len(needs)}, with pieces from two files or more {sum(l['kind'] == 'spread' for l in links)}; ${mark.spent():.2f}")
    print(Counter(len(l["pieces"]) for l in links))


def compose_inputs(link, rng):
    """What the writer is shown for one link, and the length drawn for it (two-part questions are medium or long)."""
    from evaluation.writer.generate import ALL_PERSONAS
    persona = ALL_PERSONAS.get(link["persona"])
    who = f"{persona.name}: {persona.role_description}" if persona else link["persona"]
    length = rng.choices(["medium", "long"], [LENGTHS["medium"][0], LENGTHS["long"][0]])[0]
    if link["kind"] == "chain":
        q1, q2 = link["pieces"]
        text = (f"Question 1: {q1['query']}\nAnswer 1: {q1['answer']}\n\nQuestion 2: {q2['query']}\nAnswer 2: {q2['answer']}\n\n"
                f"The words in question 2 that name the thing: {link['words']}")
    else:
        text = f"The need: {link['need']}\n\nParts of the answer:\n" + "\n".join(f"- {p['answer']}" for p in link["pieces"])
    return who, length, text


class ComposeInput(BaseModel):
    persona: str
    material: str
    query_length: str


def compose_prompt(kind):
    from ragas.prompt import PydanticPrompt

    from evaluation.writer.generate import style_examples
    from evaluation.writer.recipes import RECIPES

    class Compose(PydanticPrompt[ComposeInput, Composed]):
        input_model = ComposeInput
        output_model = Composed
    p = Compose()
    p.instruction = ((CHAIN_RULE if kind == "chain" else SPREAD_RULE) + f"\nquery_length sets how long the question is: {length_rule()}. "
                     "Count the words.\nReal questions, for their plain tone only. Take no topic or wording from them:\n"
                     + style_examples(next(r for r in RECIPES if r.name == "planned-spread")))
    p.examples = []
    return p


async def write_all(links, llm, rng):
    prompts = {k: compose_prompt(k) for k in ("chain", "spread")}
    gate = asyncio.Semaphore(16)

    async def one(link):
        who, length, text = compose_inputs(link, rng)
        async with gate:
            try:
                r = await prompts[link["kind"]].generate(llm=llm, data=ComposeInput(persona=who, material=text, query_length=length))
            except Exception as e:
                return {**link, "failed": True, "why": f"{type(e).__name__}: {str(e)[:160]}"}
        return {**link, "length": length, "skip": r.skip, "query": r.query, "description": r.description}
    return await asyncio.gather(*[one(link) for link in links])


def cmd_write(a):
    from evaluation.writer.generate import WRITER, WriterLLM, load_env, usage
    load_env()
    rows = asyncio.run(write_all(load("links.jsonl"), WriterLLM(WRITER), random.Random(42)))
    save("composed_written.jsonl", rows)
    from collections import Counter
    print(Counter(("failed" if r.get("failed") else "skip" if r.get("skip") else "written", r["kind"]) for r in rows), json.dumps(usage))


def cmd_check(a):
    from collections import Counter

    from evaluation import check_questions
    from evaluation.splits import assign_splits
    from evaluation.writer.settings import CORPUS, ROOT
    mark = setup()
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
