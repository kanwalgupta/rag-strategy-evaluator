# Mark and check stages of the question writer (docs/QUESTION_PLAN.md sections 5 and 6). Python searches and verifies; Claude
# Sonnet 5.5 judges, a different company from the writer, so their blind spots differ. Every row a stage can't prove is
# rejected and counted; nothing is repaired by hand (DECISIONS 2026-10-31).
#   python -m evaluation.writer.mark --keep 3      mark written.jsonl, keep up to 3 rows per recipe
import argparse
import json
import os
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import anthropic
from pydantic import BaseModel

from evaluation.writer.recipes import RECIPES
from evaluation.writer.spans import key_terms, locate

ROOT = Path(__file__).resolve().parent.parent.parent
DOCS = ROOT / "evaluation" / "fastapi" / "docs"
WORK = ROOT / "evaluation" / "fastapi" / "generated"
JUDGE = "claude-sonnet-5-5"
MAX_CANDIDATES = 25                                   # sections judged per piece; the most matching words first (a setting)
READER_STANDARD = """You judge as a smart, careful reader with the general background the documents expect of their audience (here, a developer who reads code). You have that field's vocabulary but not its answers: you never fill a gap from experience. Anything subject-specific must come from the text. Every yes rests on an exact quote; no quote means no."""

usage = Counter()
client = None


def ask(system, user, schema):
    """One judgment. Returns a parsed object, or None if the model declined or the reply didn't fit."""
    r = client.messages.parse(model=JUDGE, max_tokens=4000, system=system, messages=[{"role": "user", "content": user}],
                              output_format=schema, output_config={"effort": "medium"})
    usage["calls"] += 1
    usage["in"] += r.usage.input_tokens
    usage["out"] += r.usage.output_tokens
    return None if r.stop_reason == "refusal" else r.parsed_output


class Pieces(BaseModel):
    pieces: list[str]                                 # one needed part each: the shortest exact text


class Verdict(BaseModel):
    yes: bool
    quote: str = ""


class Written(BaseModel):
    expected_answer: str


class Reader(BaseModel):
    verdict: str                                      # TRUE, FALSE or NOT GIVEN
    reason: str


class Terms(BaseModel):
    terms: list[str]


def load_corpus():
    return {p.name: open(p, encoding="utf-8", newline="").read() for p in sorted(DOCS.glob("*.md"))}


def load_sections():
    from ragas.testset.graph import KnowledgeGraph
    kg = KnowledgeGraph.load(WORK / "graph.json")
    out = []
    for n in kg.nodes:
        m = n.get_property("document_metadata")
        s = n.get_property("supports") or {}
        out.append({"doc": m["doc"], "start": m["start"], "end": m["end"], "text": n.get_property("page_content"),
                    "about": s.get("about", ""), "themes": n.get_property("themes") or []})
    return out


def section_of(text, secs):
    return next((s for s in secs if s["text"] == text), None)


def candidates(terms, secs, skip=()):
    """Every section holding any of the words, most matches first. Plain word matching, never a tested search."""
    scored = []
    for s in secs:
        if (s["doc"], s["start"]) in skip:
            continue
        low = (s["text"] + " " + s["about"] + " " + " ".join(map(str, s["themes"]))).lower()
        hits = sum(1 for t in terms if t in low)
        if hits:
            scored.append((-hits, s["doc"], s["start"], s))
    scored.sort(key=lambda x: x[:3])
    return [x[3] for x in scored[:MAX_CANDIDATES]], len(scored)


def narrow(row, section):
    """The shortest exact text for each needed part (GRADING_RULES 8.3 and 8.5). A list gives one piece per item."""
    r = ask(READER_STANDARD + "\nCopy text exactly, character for character, from the passage. Nothing else.",
            f"Question: {row['query']}\nAnswer: {row['answer']}\n\nPassage:\n{section['text']}\n\n"
            "Give the shortest exact text from the passage that fully answers it. If separate parts are all needed "
            "(list items, several facts), give one entry per part; a list's lead-in sentence joins the first item. "
            "Each entry must be understandable alone: if it says 'they' or 'it', widen it to include what that refers to.",
            Pieces)
    return r.pieces if r else []


def judge_copy(row, piece, sec):
    r = ask(READER_STANDARD, f"Question: {row['query']}\nThe fact needed: {piece}\n\nPassage ({sec['doc']}):\n{sec['text']}\n\n"
            "Does this passage alone state the same fact, completely, so a reader needs nothing else? "
            "If yes, quote the shortest exact words. If no, answer no.", Verdict)
    return (sec, r.quote) if r and r.yes else None


def find_copies(row, piece, home, secs, corpus, pool):
    """Other places stating the same piece. Each is judged alone; each quote must be found exactly in that section."""
    terms = key_terms(row["query"], piece)
    cands, total = candidates(terms, secs, skip={(home["doc"], home["start"])})
    found, rejected = [], 0
    for got in pool.map(lambda s: judge_copy(row, piece, s), cands):
        if got:
            sec, quote = got
            pos = locate(quote, corpus[sec["doc"]], sec["start"], sec["end"])
            if pos:
                found.append({"doc": sec["doc"], "start": pos[0], "end": pos[1], "text": corpus[sec["doc"]][pos[0]:pos[1]]})
            else:
                rejected += 1
    return found, {"candidates": total, "judged": len(cands), "bad_quotes": rejected}


def proof_of_absence(row, what, secs, pool, skip=()):
    """Is `what` answered anywhere? Words from the writer and the judge; every match judged. Any yes rejects the row.
    Returns (absent, the search record for the note)."""
    extra = ask("List words a document would use if it answered this, including synonyms and code names. Short terms only.",
                what, Terms)
    terms = sorted({t.lower() for t in (row.get("search_terms") or []) + (extra.terms if extra else []) if len(t) > 2})
    counts = {t: sum(t in s["text"].lower() for s in secs) for t in terms}
    cands, total = candidates(terms, secs, skip=skip)

    def check(sec):
        r = ask(READER_STANDARD, f"The question: {what}\n\nPassage ({sec['doc']}):\n{sec['text']}\n\nDoes this passage answer it, "
                "fully or in part? Quote the exact words if yes. If not, answer no.", Verdict)
        return (sec, r) if r and r.yes and r.quote and r.quote in sec["text"] else None
    hits = [h for h in pool.map(check, cands) if h]
    note = f"Search terms and sections matched: {counts}; {len(cands)} of {total} matching sections judged, {len(hits)} answered it."
    return not hits, note


def not_answered_alone(row, pieces, sections_used):
    """Two-piece rows: each section alone must not already answer the question, or it isn't really two pieces."""
    for sec in sections_used:
        r = ask(READER_STANDARD, f"Question: {row['query']}\n\nPassage:\n{sec['text']}\n\nDoes this passage alone answer the whole "
                "question? Quote if yes.", Verdict)
        if r and r.yes:
            return False
    return True


def expected(row, spans):
    text = "\n---\n".join(g["text"] for g in spans)
    r = ask(READER_STANDARD, f"Question: {row['query']}\n\nMarked text:\n{text}\n\nWrite the ideal short answer. Claim only what "
            "the marked text states, and what every version of it states.", Written)
    return r.expected_answer if r else ""


def reader_check(question, answer, spans):
    text = "\n---\n".join(g["text"] for g in spans) or "(no text)"
    r = ask(READER_STANDARD, f"Question: {question}\nExpected answer: {answer}\n\nText:\n{text}\n\nUsing only this text, is the "
            "expected answer TRUE, FALSE or NOT GIVEN? Quote behind any TRUE.", Reader)
    return r.verdict.strip().upper() if r else "NOT GIVEN", r.reason if r else ""


def build_row(row, recipe, secs, corpus, pool):
    """One written row to one checked row, or (None, reason). Each failure is named, so a prompt can be fixed for it."""
    if row.get("failed"):
        return None, "writer failed"
    if row.get("skip") or not row.get("query"):
        return None, "writer skipped"
    used = [section_of(c, secs) for c in row["contexts"]]
    if not all(used):
        return None, "section not matched"
    base = {"question": row["query"], "source": "ragas-written", "kind": recipe.kind, "tags": list(recipe.tags), "evidence": []}

    if recipe.outcome in ("unanswerable", "false-premise"):
        note = ""
        for q in row["quote"].split("||"):
            for s in used:
                pos = locate(q, corpus[s["doc"]], s["start"], s["end"])
                if pos:
                    base["evidence"].append({"doc": s["doc"], "start": pos[0], "end": pos[1], "text": corpus[s["doc"]][pos[0]:pos[1]]})
                    break
        if recipe.outcome == "false-premise" and not base["evidence"]:
            return None, "evidence quote not in the file"
        if recipe.outcome == "false-premise":
            verdict, why = reader_check(row["query"], row["answer"], base["evidence"])
            if verdict != "TRUE":
                return None, f"reader check {verdict}"
            note = "False premise: the evidence contradicts the question's assumption."
        else:
            absent, note = proof_of_absence(row, row["query"], secs, pool)
            if not absent:
                return None, "proof of absence failed: answered somewhere"
        return {**base, "type": "unanswerable", "gold": [], "reference_answer": "NOT IN CORPUS",
                "expected_answer": row["answer"], "note": note}, "kept"

    home = used[-1] if "exclusion-elsewhere" == recipe.name else None
    parts = []
    for sec in ([home] if home else used):
        for quote in narrow(row, sec):
            pos = locate(quote, corpus[sec["doc"]], sec["start"], sec["end"])
            if not pos:
                return None, "narrowed quote not in the file"
            parts.append((sec, {"doc": sec["doc"], "start": pos[0], "end": pos[1], "text": corpus[sec["doc"]][pos[0]:pos[1]]}))
    if not parts:
        return None, "no answer text"
    if recipe.pair and recipe.name in ("comparison", "chained") and not not_answered_alone(row, parts, used):
        return None, "one section already answers it: not really two pieces"

    gold, notes = [], []
    for i, (sec, span) in enumerate(parts, 1):
        copies, info = find_copies(row, span["text"], sec, secs, corpus, pool)
        notes.append(f"piece {i}: {info['judged']} of {info['candidates']} candidate sections judged, {len(copies)} copies")
        for g in [span] + copies:
            gold.append({**g, "piece": i} if len(parts) > 1 else g)
    gold = dedupe(gold)
    if recipe.outcome == "partly":
        absent, note = proof_of_absence(row, row.get("absent_part") or row["query"], secs, pool)
        if not absent:
            return None, "proof of absence failed: second part is answered"
        notes.append(f"Not in the documents: {row.get('absent_part')}. {note}")
    answer = expected(row, gold) if recipe.outcome == "answer" else row["answer"]
    if not answer:
        return None, "no expected answer"
    verdict, why = reader_check(row["query"], answer, gold)
    if verdict == "FALSE" or (verdict == "NOT GIVEN" and recipe.outcome == "answer"):
        return None, f"reader check {verdict}: {why[:90]}"
    out = {**base, "type": "lookup", "gold": gold, "reference_answer": gold[0]["text"], "expected_answer": answer, "note": "; ".join(notes)}
    if len(gold) > 1:
        out["gold_mode"] = "all" if len(parts) > 1 else "any"
    return out, "kept"


def dedupe(gold):
    """Overlapping spans of the same piece keep the longest; a checker rule."""
    out = []
    for g in sorted(gold, key=lambda x: (x["doc"], x["start"], -x["end"])):
        if out and out[-1]["doc"] == g["doc"] and g["start"] < out[-1]["end"]:
            continue
        out.append(g)
    return out


def main():
    global client
    for line in open(ROOT / ".env", encoding="utf-8"):
        if "=" in line:
            k, v = line.strip().split("=", 1)
            os.environ.setdefault(k, v)
    client = anthropic.Anthropic()
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", type=int, default=3)
    ap.add_argument("--in", dest="infile", default="written.jsonl")
    ap.add_argument("--out", default="gate1.jsonl")
    a = ap.parse_args()
    rows = [json.loads(line) for line in open(WORK / a.infile, encoding="utf-8")]
    secs, corpus = load_sections(), load_corpus()
    by_name = {r.name: r for r in RECIPES}
    kept, log = [], []
    with ThreadPoolExecutor(6) as pool:
        for name, recipe in by_name.items():
            n = 0
            for row in [r for r in rows if r["recipe"] == name]:
                if n >= a.keep:
                    break
                try:
                    built, why = build_row(row, recipe, secs, corpus, pool)
                except anthropic.APIError as e:
                    built, why = None, f"API error {type(e).__name__}"
                log.append({"recipe": name, "outcome": why, "question": row.get("query", "")})
                print(f"{name:20} {why[:60]:60} {str(row.get('query'))[:60]}", flush=True)
                if built:
                    n += 1
                    kept.append({"recipe": name, **built})
    ids = []
    for i, r in enumerate(kept, 1):
        r.pop("recipe")
        ids.append({"id": f"qw-{i:03d}", **r})
    (WORK / a.out).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in ids), encoding="utf-8")
    (WORK / "mark_log.json").write_text(json.dumps(log, indent=1, ensure_ascii=False), encoding="utf-8")
    print(Counter(re.sub(r":.*", "", x["outcome"]) for x in log))
    print(dict(usage), f"cost ${usage['in'] * 2 / 1e6 + usage['out'] * 10 / 1e6:.2f}")


if __name__ == "__main__":
    main()
