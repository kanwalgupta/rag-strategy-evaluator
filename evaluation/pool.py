# Pooled judgments (DECISIONS 2026-11-09; TREC practice): a key written in advance misses places that restate a fact, and a
# setup that returns such a place is scored as missing it. So every passage the compared setups hand over (the same
# 2,000-token budget the scores use) that does not already hold a needed piece is shown to a judge, which says which pieces
# it states and quotes them. Python checks every quote is in the file; a quote that isn't is thrown away, never repaired.
# The judge only reads language: whether a place counts is decided by an exact quote, and every score stays plain Python.
# A place no setup returns is never judged: pooling fixes the scores of the setups compared, not every gap in a key.
# Two steps, because the search models and the judge's library live in different environments (README):
#   python -m evaluation.pool collect --corpus squad --questions generated/cmp3_filtered.jsonl     free: the passages to judge
#   python -m evaluation.pool judge --corpus squad --questions generated/cmp3_filtered.jsonl --limit 2 --budget 1   (writer env)
import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from pydantic import BaseModel

from evaluation.writer import trace
from evaluation.writer.settings import PROFILES
from evaluation.writer.spans import clean_span, locate

ROOT = Path(__file__).resolve().parent.parent
JUDGE = "claude-sonnet-5-5"
PRICE_IN, PRICE_OUT = 2, 10                           # dollars per million tokens, as evaluation/writer/mark.py counts Sonnet
AT_ONCE = 16                                          # judge calls in flight
VERSION = "3"                                         # raise when the prompt or the rules here change (2: same feature; 3: stands alone)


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
    return (f"You judge as a smart, careful reader with the general background the documents expect of their audience (here, "
            f"{audience}). You have that field's vocabulary but not its answers: you never fill a gap from experience. Anything "
            "subject-specific must come from the text. Every yes rests on an exact quote; no quote means no.")


def prompt(row, passage, numbers, audience):
    facts = pieces_of(row)
    needed = "\n".join(f"{n}. {facts[n][0]['text']}" for n in numbers)
    system = reader(audience)
    user = (f"Question: {row['question']}\nExpected answer: {row['expected_answer']}\n\nNeeded parts, each as worded in one place:\n"
            f"{needed}\n\nPassage ({passage['doc']}):\n{passage['text']}\n\nWhich numbered parts does this passage state, in any wording? "
            "Different wording counts, and code counts. A part counts only if a reader who found this passage instead of the "
            "place quoted above would get the same fact for this answer. For each, give its number and the shortest exact quote, "
            "copied character for character, understandable alone: it must say what it is about. It must concern the same feature "
            "or subject as the question: the same statement about a different feature, or a general rule the passage doesn't tie to "
            "it, is not enough. A related topic or a shared name is not enough either. If none, return an empty list.")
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
    r = ask(reader(audience), f"Text: {span['text']}\n\nRead alone, with nothing before it, is it clear what this text is about? "
            "Answer no if 'this', 'it', 'they', 'his', 'her' or a similar word points at something it never names. Quote the words "
            "that name it if yes.", Verdict)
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


def new_places(row, judged):
    """Places the key does not hold yet, each once; a place inside one the key has (or one already added) is not new."""
    out = []
    for f in sorted(judged, key=lambda x: -(x["end"] - x["start"])):
        if not any(g["doc"] == f["doc"] and g["start"] <= f["start"] and f["end"] <= g["end"] for g in row["gold"] + out):
            out.append(f)
    return sorted(out, key=lambda x: (x["doc"], x["start"]))


def judge_all(rows, todo, corpus, ask, budget=None, spent=lambda: 0.0):
    """Step 2: every question's pooled places, {id: {"added": [...], "judged": n, "thrown": [...]}}."""
    docs = folder_of(corpus) / "docs"
    audience = PROFILES[corpus]["audience"]
    texts, report = {}, {}
    with ThreadPoolExecutor(AT_ONCE) as ex:
        for row in rows:
            if budget is not None and spent() >= budget:
                print(f"STOPPED at the ${budget:.2f} budget before {row['id']}")
                break
            work = todo[row["id"]]
            for t in work["todo"]:
                d = t["passage"]["doc"]
                texts.setdefault(d, open(docs / d, encoding="utf-8", newline="").read())
            results = list(ex.map(lambda t: judge_passage(ask, row, t["passage"], t["pieces"], texts[t["passage"]["doc"]], audience),
                                  work["todo"]))
            judged = [{**f, "setups": t["setups"]} for t, (found, _) in zip(work["todo"], results) for f in found]
            added = new_places(row, judged)
            report[row["id"]] = {"question": row["question"], "passages": work["passages"], "judged": len(work["todo"]),
                                 "added": added, "thrown": [q for _, th in results for q in th]}
            print(f"{row['id']}: {work['passages']} passages, {len(work['todo'])} judged, {len(added)} places added  ${spent():.2f}",
                  flush=True)
    return report


def pooled_row(row, added):
    """The row with its pooled places joined to the key as copies of their pieces; the note says which they are."""
    gold = list(row["gold"])
    for a in added:
        gold.append({k: a[k] for k in ("doc", "start", "end", "text")} | ({"piece": a["piece"]} if row.get("gold_mode") == "all" else {}))
    note = row.get("note", "")
    if added:
        note += f"; pooled (v{VERSION}): " + ", ".join(f"{a['doc']} {a['start']} piece {a['piece']}" for a in added)
    return {**row, "gold": gold, "note": note}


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["collect", "judge"])
    ap.add_argument("--corpus", required=True, choices=sorted(PROFILES))
    ap.add_argument("--questions", required=True, help="file under evaluation/<corpus>/")
    ap.add_argument("--limit", type=int, default=0, help="judge: the first n questions only")
    ap.add_argument("--ids", default="", help="judge: these question ids only, comma separated")
    ap.add_argument("--budget", type=float, help="judge: stop before a question once this many dollars are spent")
    a = ap.parse_args()
    folder = folder_of(a.corpus)
    path = folder / a.questions
    stem = path.stem
    rows = [r for r in (json.loads(line) for line in open(path, encoding="utf-8")) if r["gold"]]
    todo_path = folder / "generated" / f"{stem}_pool_todo.jsonl"
    if a.step == "collect":
        out = collect(rows, a.corpus)
        todo_path.write_text("".join(json.dumps(t, ensure_ascii=False) + "\n" for t in out), encoding="utf-8")
        print(f"{todo_path}: {sum(len(t['todo']) for t in out)} passages to judge for {len(out)} questions "
              f"(of {sum(t['passages'] for t in out)} handed over)")
        return
    if a.budget is None:
        ap.error("judge needs --budget")
    todo = {t["id"]: t for t in map(json.loads, open(todo_path, encoding="utf-8"))}
    rows = [r for r in rows if not a.ids or r["id"] in a.ids.split(",")][: a.limit or None]
    print("trace:", trace.start(folder / "generated", "pool"))
    ask, spent, tokens = anthropic_ask()
    t0 = time.perf_counter()
    report = judge_all(rows, todo, a.corpus, ask, a.budget, spent)
    report_path = folder / "generated" / f"{stem}_pool_report.json"     # earlier questions' results are kept
    report = {**(json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}), **report}
    report_path.write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    with open(folder / "generated" / f"{stem}_pooled.jsonl", "w", encoding="utf-8") as f:
        for r in (json.loads(line) for line in open(path, encoding="utf-8")):
            if r["id"] in report:
                f.write(json.dumps(pooled_row(r, report[r["id"]]["added"]), ensure_ascii=False) + "\n")
    print(f"spent ${spent():.2f} ({tokens['in']} tokens in, {tokens['out']} out), {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
