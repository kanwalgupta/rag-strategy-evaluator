# Pooled judgments (DECISIONS 2026-11-09; TREC practice): a key written in advance misses places that restate a fact, and a
# setup that returns such a place is scored as missing it. So every passage the compared setups hand over (the same
# 2,000-token budget the scores use) that does not already hold a needed piece is shown to a judge, which says which pieces
# it states and quotes them. Python checks every quote is in the file; a quote that isn't is thrown away, never repaired.
# The judge only reads language: whether a place counts is decided by an exact quote, and every score stays plain Python.
# A place no setup returns is never judged: pooling fixes the scores of the setups compared, not every gap in a key.
# Identical text is one copy everywhere (DECISIONS 2026-11-09, "Pooling wired into the pipeline"): a quote accepted as a
# new place is also added at every other place in the documents (any file) holding exactly the same text, so two identical
# lines are never treated differently. Each added place says where it came from in the row's note.
# The pooled key is written next to the questions file as <name>_pooled.jsonl; `python -m evaluation.run` grades with it
# when it matches the questions file (evaluation/run.py, pooled_choice).
# One command runs both steps, in the writer environment (requirements-writer.txt; it holds the search libraries too):
#   python -m evaluation.pool all --corpus squad --questions generated/cmp3_filtered.jsonl --budget 1        (paid)
# The two steps can still run alone: collect (free; main or writer environment) and judge (paid; writer environment):
#   python -m evaluation.pool collect --corpus squad --questions generated/cmp3_filtered.jsonl
#   python -m evaluation.pool judge --corpus squad --questions generated/cmp3_filtered.jsonl --limit 2 --budget 1
import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from pydantic import BaseModel

from evaluation.writer import prompts, trace
from evaluation.writer.prompts import fill
from evaluation.writer.settings import PROFILES
from evaluation.writer.spans import clean_span, locate

ROOT = Path(__file__).resolve().parent.parent
JUDGE = "claude-sonnet-5-5"
PRICE_IN, PRICE_OUT = 2, 10                           # dollars per million tokens, as evaluation/writer/mark.py counts Sonnet
AT_ONCE = 16                                          # judge calls in flight
VERSION = "4"                                         # raise when the prompt or the rules here change (2: same feature; 3: stands
#                                                       alone; 4: identical text added everywhere, no overlapping places)
JUDGED = "pooled: judged"                             # where an added place came from (the row's note)
SAME_TEXT = "pooled: same text as {doc}@{start}"
READER_FILE = prompts.FOLDER / "reader_standard_v1.txt"   # versioned files (DECISIONS section 4): the same careful reader as the writer's
COPIES_PROMPT = prompts.FOLDER / "pool_copies_v1.txt"
STANDS_ALONE = prompts.FOLDER / "pool_stands_alone_v1.txt"


class Stated(BaseModel):
    piece: int
    quote: str


class Copies(BaseModel):
    stated: list[Stated]


class Verdict(BaseModel):
    yes: bool
    quote: str


def folder_of(corpus):
    return ROOT / "evaluation" / corpus


def pieces_of(row):
    """{piece number: its spans}. An 'any' row is one piece whose spans are its copies."""
    out = {}
    for g in row["gold"]:
        out.setdefault(g.get("piece", 1) if row.get("gold_mode") == "all" else 1, []).append(g)
    return out


def pool(work):
    """{question id: [(passage, setups that handed it over)]}, each distinct passage once."""
    out = {}
    for q, (chunking, method), passages, _ in work:
        seen = out.setdefault(q["id"], {})
        for p in passages:
            seen.setdefault((p["doc"], p["start"], p["end"]), (p, []))[1].append(f"{chunking}/{method}")
    return {i: list(v.values()) for i, v in out.items()}


def open_pieces(row, passage):
    """The pieces this passage does not already give: no copy of them is a hit in it (the scores' own half-span rule)."""
    from evaluation.grader import is_hit
    return [n for n, spans in pieces_of(row).items() if not any(is_hit(g, [passage]) for g in spans)]


def collect(rows, corpus):
    """Step 1, local and free: for each question, the passages any setup hands over that still lack a piece, with the
    pieces to ask about and the setups that returned them."""
    from evaluation.answers import prepare, setups
    pooled = pool(prepare(rows, corpus, setups()))
    out = []
    for row in rows:
        passages = pooled.get(row["id"], [])
        todo = [{"passage": {k: p[k] for k in ("doc", "start", "end", "text")}, "setups": who, "pieces": open_pieces(row, p)}
                for p, who in passages]
        out.append({"id": row["id"], "passages": len(passages), "todo": [t for t in todo if t["pieces"]]})
    return out


def reader(audience):
    return fill(READER_FILE, audience=audience)


def prompt(row, passage, numbers, audience):
    facts = pieces_of(row)
    needed = "\n".join(f"{n}. {facts[n][0]['text']}" for n in numbers)
    system = reader(audience)
    user = fill(COPIES_PROMPT, question=row["question"], answer=row["expected_answer"], needed=needed, doc=passage["doc"],
                passage=passage["text"])
    return system, user


def place(passage, quote, text):
    """The quote as a marked place inside the passage's own text, or None when it isn't there exactly."""
    pos = locate(quote, text, passage["start"], passage["end"])
    if not pos:
        return None
    a, b = clean_span(text, *pos)
    return {"doc": passage["doc"], "start": a, "end": b, "text": text[a:b]} if a < b else None


def stands_alone(ask, span, audience):
    """Marked text must make sense with nothing before it, as the question writer's own check asks (writer/mark.py): a
    pooled quote opening 'his debt to fortune ...' never named whose (sample, 2026-11-09)."""
    r = ask(reader(audience), fill(STANDS_ALONE, text=span["text"]), Verdict)
    return bool(r and r.yes)


def judge_passage(ask, row, passage, numbers, text, audience):
    """One judge call for one passage, and one more for each place it gives: the new places, each with its piece, and the
    quotes thrown away."""
    reply = ask(*prompt(row, passage, numbers, audience), Copies)
    found, thrown = [], []
    for s in (reply.stated if reply else []):
        span = place(passage, s.quote, text) if s.piece in numbers else None
        if span and stands_alone(ask, span, audience):
            found.append({**span, "piece": s.piece})
        else:
            thrown.append(s.quote)
            trace.record("quote not in the passage, piece not asked, or not understandable alone: thrown away", id=row["id"],
                         doc=passage["doc"], piece=s.piece, quote=s.quote, in_passage=bool(span))
    return found, thrown


def overlaps(a, b):
    return a["doc"] == b["doc"] and a["start"] < b["end"] and b["start"] < a["end"]


def new_places(row, judged):
    """Places the key does not hold yet, each once; a place inside one the key has (or one already added) is not new. A
    place that overlaps one of them without being inside it is not added either: spans of one row must not overlap
    (GRADING_RULES section 8, the checker), and the overlapped place already sits there."""
    out = []
    for f in sorted(judged, key=lambda x: -(x["end"] - x["start"])):
        hit = [g for g in row["gold"] + out if overlaps(f, g)]
        if not hit:
            out.append({**f, "origin": JUDGED})
        elif not any(g["start"] <= f["start"] and f["end"] <= g["end"] for g in hit):
            trace.record("judged place overlaps a place in the key or one added: not added", id=row["id"], doc=f["doc"],
                         start=f["start"], end=f["end"])
    return sorted(out, key=lambda x: (x["doc"], x["start"]))


def occurrences(needle, text):
    """Every start position of needle in text, overlapping ones too, each checked by slicing."""
    out, i = [], text.find(needle)
    while needle and i != -1:
        if text[i:i + len(needle)] == needle:
            out.append(i)
        i = text.find(needle, i + 1)
    return out


def same_text(row, added, texts):
    """Identical text is one copy everywhere: for each judged place, every other place in the documents (any file) whose
    text is exactly the same, character for character, joins the key as a copy of the same piece, unless the key (or a
    place added before it) already holds it or overlaps it. Near-matches are never added. Returns the places to add."""
    out = []
    for a in [x for x in added if x.get("origin") == JUDGED]:
        for doc in sorted(texts):
            for start in occurrences(a["text"], texts[doc]):
                twin = {"doc": doc, "start": start, "end": start + len(a["text"]), "text": a["text"], "piece": a["piece"],
                        "origin": SAME_TEXT.format(doc=a["doc"], start=a["start"])}
                hit = [g for g in row["gold"] + added + out if overlaps(twin, g)]
                if not hit:
                    out.append(twin)
                elif not any(g["start"] <= twin["start"] and twin["end"] <= g["end"] for g in hit):
                    trace.record("same text overlaps a place in the key or one added: not added", id=row["id"], doc=doc,
                                 start=start, end=twin["end"], twin_of=f"{a['doc']}@{a['start']}")
    return out


def corpus_texts(docs):
    """{file name: text} of every document a parser reads, as stored on disk (no line-ending translation)."""
    from evaluation.config import READABLE
    return {p.name: open(p, encoding="utf-8", newline="").read() for p in sorted(Path(docs).iterdir())
            if p.is_file() and p.suffix.lower() in READABLE}


def judge_all(rows, todo, corpus, ask, budget=None, spent=lambda: 0.0):
    """Step 2: every question's pooled places, {id: {"added": [...], "judged": n, "thrown": [...]}}. "added" holds the
    judged places and their identical-text copies, each with its origin."""
    texts = corpus_texts(folder_of(corpus) / "docs")
    audience = PROFILES[corpus]["audience"]
    report = {}
    with ThreadPoolExecutor(AT_ONCE) as ex:
        for row in rows:
            if budget is not None and spent() >= budget:
                print(f"STOPPED at the ${budget:.2f} budget before {row['id']}")
                break
            work = todo[row["id"]]
            results = list(ex.map(lambda t: judge_passage(ask, row, t["passage"], t["pieces"], texts[t["passage"]["doc"]], audience),
                                  work["todo"]))
            judged = [{**f, "setups": t["setups"]} for t, (found, _) in zip(work["todo"], results) for f in found]
            added = new_places(row, judged)
            twins = same_text(row, added, texts)
            added = sorted(added + twins, key=lambda x: (x["doc"], x["start"]))
            report[row["id"]] = {"question": row["question"], "passages": work["passages"], "judged": len(work["todo"]),
                                 "added": added, "thrown": [q for _, th in results for q in th]}
            print(f"{row['id']}: {work['passages']} passages, {len(work['todo'])} judged, {len(added)} places added "
                  f"({len(twins)} of them the same text elsewhere)  ${spent():.2f}", flush=True)
    return report


def pooled_row(row, added):
    """The row with its pooled places joined to the key as copies of their pieces; the note says which they are and where
    each came from. A one-place row that gains copies becomes an "any" row (any copy is enough), with each span's text, as
    the checker's rules ask of a row with several spans."""
    gold = list(row["gold"])
    if added and len(gold) == 1 and "text" not in gold[0]:           # a one-span row's text is its reference_answer
        gold = [{**gold[0], "text": row["reference_answer"]}]
    for a in added:
        gold.append({k: a[k] for k in ("doc", "start", "end", "text")} | ({"piece": a["piece"]} if row.get("gold_mode") == "all" else {}))
    note = row.get("note", "")
    if added:
        note += f"; pooled (v{VERSION}): " + ", ".join(f"{a['doc']} {a['start']} piece {a['piece']} ({a.get('origin', JUDGED)})"
                                                       for a in added)
    out = {**row, "gold": gold, "note": note}
    if added and len(gold) > 1 and "gold_mode" not in row:
        out["gold_mode"] = "any"
    return out


def anthropic_ask():
    """The judge, with its spending counted from the replies' token counts and every call traced."""
    import anthropic
    from evaluation.env import load_env
    load_env()
    client, tokens = anthropic.Anthropic(max_retries=8), {"in": 0, "out": 0}

    def ask(system, user, schema):
        r = client.messages.parse(model=JUDGE, max_tokens=2000, system=system, messages=[{"role": "user", "content": user}],
                                  output_format=schema, output_config={"effort": "medium"})
        tokens["in"] += r.usage.input_tokens
        tokens["out"] += r.usage.output_tokens
        out = None if r.stop_reason == "refusal" else r.parsed_output
        trace.record("model", model=JUDGE, prompt=user, reply=trace.reply_of(out), stop=r.stop_reason,
                     tokens_in=r.usage.input_tokens, tokens_out=r.usage.output_tokens)
        return out
    return ask, lambda: tokens["in"] * PRICE_IN / 1e6 + tokens["out"] * PRICE_OUT / 1e6, tokens


def pooled_path(path):
    """Where the pooled key of a questions file is written: next to it, as <name>_pooled.jsonl (evaluation/run.py looks
    there)."""
    path = Path(path)
    return path.with_name(f"{path.stem}_pooled.jsonl")


def run_collect(rows, corpus, todo_path):
    """Step 1, written to the todo file; returns its lines."""
    out = collect(rows, corpus)
    todo_path.write_text("".join(json.dumps(t, ensure_ascii=False) + "\n" for t in out), encoding="utf-8")
    print(f"{todo_path}: {sum(len(t['todo']) for t in out)} passages to judge for {len(out)} questions "
          f"(of {sum(t['passages'] for t in out)} handed over)")
    return out


def run_judge(rows, corpus, path, todo_path, budget, folder):
    """Step 2 on the todo file: the report (earlier questions' results kept) and the pooled key next to the questions file.
    The pooled key holds every question of the file that has its answer (all judged so far) and every unanswerable one
    unchanged; a question with an answer not judged yet is left out, so a partly pooled file never passes for a whole one
    (the run then refuses it and says why)."""
    todo = {t["id"]: t for t in map(json.loads, open(todo_path, encoding="utf-8"))}
    print("trace:", trace.start(folder / "generated", "pool"))
    ask, spent, tokens = anthropic_ask()
    t0 = time.perf_counter()
    report = judge_all(rows, todo, corpus, ask, budget, spent)
    report_path = folder / "generated" / f"{path.stem}_pool_report.json"     # earlier questions' results are kept
    report = {**(json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}), **report}
    report_path.write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    write_pooled(path, report)
    trace.record("prompt files", files=prompts.loaded())
    print(f"spent ${spent():.2f} ({tokens['in']} tokens in, {tokens['out']} out), {time.perf_counter() - t0:.0f}s; "
          f"prompts {', '.join(prompts.loaded())}")
    return report


def write_pooled(path, report):
    out = pooled_path(path)
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        for r in (json.loads(line) for line in open(path, encoding="utf-8") if line.strip()):
            if r["id"] in report:
                f.write(json.dumps(pooled_row(r, report[r["id"]]["added"]), ensure_ascii=False) + "\n")
            elif not r["gold"]:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{out}: the pooled key")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["collect", "judge", "all"], help="all = collect, then judge, in one process")
    ap.add_argument("--corpus", required=True, choices=sorted(PROFILES))
    ap.add_argument("--questions", required=True, help="file under evaluation/<corpus>/")
    ap.add_argument("--limit", type=int, default=0, help="judge: the first n questions only")
    ap.add_argument("--ids", default="", help="judge: these question ids only, comma separated")
    ap.add_argument("--budget", type=float, help="judge: stop before a question once this many dollars are spent")
    a = ap.parse_args(argv)
    if a.step != "collect" and a.budget is None:
        ap.error(f"{a.step} needs --budget")
    folder = folder_of(a.corpus)
    path = folder / a.questions
    rows = [r for r in (json.loads(line) for line in open(path, encoding="utf-8") if line.strip()) if r["gold"]]
    todo_path = folder / "generated" / f"{path.stem}_pool_todo.jsonl"
    if a.step in ("collect", "all"):
        run_collect(rows, a.corpus, todo_path)
    if a.step in ("judge", "all"):
        rows = [r for r in rows if not a.ids or r["id"] in a.ids.split(",")][: a.limit or None]
        run_judge(rows, a.corpus, path, todo_path, a.budget, folder)


if __name__ == "__main__":
    main()
