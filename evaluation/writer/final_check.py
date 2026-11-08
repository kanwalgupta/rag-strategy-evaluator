# The final check of a several-page question (Kanwal, DECISIONS 2026-11-07). A model from a different maker than the one that
# wrote and checked the question (Sonnet plans and checks several-page questions; this is OpenAI) reads the question with its
# answer key and the pages around it, and answers each review question with quotes. Plain Python then keeps or drops the row
# from those answers, so every drop names the check that failed and why. A finding whose quote is not in the named document is
# not trusted and is set aside, and recorded. Every call and every decision goes to the run's trace.
#   WRITER_CORPUS=squad python -m evaluation.writer.final_check composed.jsonl comparison_composed.jsonl
import argparse
import json
from concurrent.futures import ThreadPoolExecutor

from pydantic import BaseModel

from evaluation.writer import trace
from evaluation.writer.compose import labelled, setup, squash, where
from evaluation.writer.settings import AUDIENCE, WORK

MODEL = "gpt-6.1-sol"                                 # another maker than the planner and checks (Sonnet); a setting
OTHERS = 20                                           # best-scored other sections shown, ranked by JEV (not a search setup)
AT_ONCE = 8


class Missing(BaseModel):
    doc: str
    quote: str
    why: str


class PieceIssue(BaseModel):
    piece: int
    why: str


class CopyIssue(BaseModel):
    piece: int
    doc: str
    quote: str
    why: str


class Review(BaseModel):
    real_question: bool
    real_question_why: str
    one_page_answers_all: bool
    one_page_doc: str
    one_page_quote: str
    missing: list[Missing]
    unneeded: list[PieceIssue]
    bad_copies: list[CopyIssue]
    answer_supported: bool
    answer_why: str
    other_value: bool
    other_value_doc: str
    other_value_quote: str


SYSTEM = (f"You review test questions for a search benchmark over a set of documents read by {AUDIENCE}. You judge as a smart, "
          "careful reader of those documents who has the field's vocabulary but not its answers: you never fill a gap from your own "
          "knowledge, and every finding rests on an exact quote from the material you are shown, copied character for character.")

TASK = """This question is meant to need text from more than one document. A search system will be scored on it by whether it returns at
least one place of EVERY piece of the answer key.
Places with the same piece number are copies: any one of them is enough. So the key must be fair: every piece needed, no needed
item missing, every copy really stating its piece, and the question really needing more than one page.

Question (asked by {persona}): {question}
Kind: {kind}
Expected answer: {answer}

Answer key:
{key}

Other related sections of the documents:
{others}

Answer each review question from this material only:
real_question: would this person really ask this, as one question about one need? Not contrived, not two questions joined, and it
  does not give away its own answer.
one_page_answers_all: can a reader answer the question correctly from one single document alone, using any of its sections shown
  above (in the key or not), even in other words or with other figures than the expected answer? A question that one document
  answers does not need several pages. If yes, give that document in one_page_doc and in one_page_quote the words that answer
  the part of the question the key takes from another document.
missing: items or facts the question asks for that a section above states but the key and the expected answer leave out, or a
  section that states a piece more directly than the key's places and is not one of them. For each: doc, quote, why. Empty if none.
unneeded: pieces the question can be fully answered without. For each: piece number and why. Empty if none.
bad_copies: places in the key that do not state their piece's fact (another feature, another thing, only a related topic, or
  not understandable alone). For each: piece, doc, quote of the place, why. Empty if none.
answer_supported: does the key's text support every claim in the expected answer, without guessing?
other_value: does a section above give a different value or answer for the same point about the same thing (another year,
  version, place or condition) that the question does not rule out, so the question has two right answers? If yes, give the
  document in other_value_doc and the words in other_value_quote."""


def material(row, secs, corpus, mark):
    """The key, piece by piece, each place with its document, headings and whole section; then the most related other
    sections, chosen by JEV, with their documents and headings."""
    home = []
    lines = []
    for g in sorted(row["gold"], key=lambda g: (g["piece"], g["doc"], g["start"])):
        sec = next((s for s in secs if s["doc"] == g["doc"] and s["start"] <= g["start"] < s["end"]), None)
        if sec and sec not in home:
            home.append(sec)
        lines.append(f"Piece {g['piece']} | {where(g['doc'], g['start'], corpus)} | document {g['doc']}\n  place: {g['text']}\n"
                     f"  its section: {sec['text'] if sec else ''}")
    # The best-scored sections, with no cut-off: JEV's 0.7 band kept 1 related section for 'Which is older, the opening of the
    # Tethys Ocean or the break-up of Rodinia?', leaving out the article that states both (2-row test, 2026-11-07).
    scores = mark.help_scores(row["question"], secs)
    ranked = [secs[i] for _, i in sorted(((p, i) for i, p in enumerate(scores)), key=lambda x: -x[0])]
    others = [s for s in ranked if s not in home][:OTHERS]
    trace.record("final check material", question=row["question"], key_sections=[(s["doc"], s["start"]) for s in home],
                 others=[(s["doc"], s["start"], round(scores[secs.index(s)], 3)) for s in others])
    shown = "\n\n".join(f"[document {s['doc']}] {labelled(s, corpus)['text']}" for s in others) or "(none)"
    return "\n\n".join(lines), shown


def resolve(doc, corpus):
    """The file a finding names, by file name or by the title shown with its sections ('Geological history of Earth' for
    Geological_history_of_Earth.txt): the model may cite either (2-row test, 2026-11-07)."""
    if doc in corpus:
        return doc
    name = squash(doc).lower()
    return next((d for d in corpus if squash(where(d, 0, {})[len("Document: "):]).lower() == name), None)


def found(doc, quote, corpus):
    """A finding counts only if every paragraph of its quote is really in the document it names."""
    d = resolve(doc, corpus)
    parts = [squash(p) for p in quote.split("\n\n") if p.strip()]
    text = squash(corpus.get(d, "")) if d else ""
    return bool(parts) and all(len(p.split()) >= 2 and p in text for p in parts)


def decide(review, corpus):
    """Plain Python: keep only if every review question passes. Returns (keep, failed checks, findings set aside)."""
    failed, aside = [], []
    if not review.real_question:
        failed.append(f"not a real question: {review.real_question_why}")
    if review.one_page_answers_all:
        if found(review.one_page_doc, review.one_page_quote, corpus):
            failed.append(f"one page answers all: {review.one_page_doc}")
        else:
            aside.append(("one page answers all", review.one_page_doc, review.one_page_quote))
    for m in review.missing:
        (failed.append(f"missing: {m.doc}: {m.why}") if found(m.doc, m.quote, corpus) else aside.append(("missing", m.doc, m.quote)))
    for u in review.unneeded:
        failed.append(f"unneeded piece {u.piece}: {u.why}")
    for b in review.bad_copies:
        (failed.append(f"bad copy of piece {b.piece}: {b.doc}: {b.why}") if found(b.doc, b.quote, corpus)
         else aside.append(("bad copy", b.doc, b.quote)))
    if not review.answer_supported:
        failed.append(f"answer not supported: {review.answer_why}")
    if review.other_value:
        if found(review.other_value_doc, review.other_value_quote, corpus):
            failed.append(f"another value for the point, not ruled out: {review.other_value_doc}")
        else:
            aside.append(("another value", review.other_value_doc, review.other_value_quote))
    return not failed, failed, aside


def check(row, secs, corpus, mark, client):
    key, others = material(row, secs, corpus, mark)
    prompt = TASK.format(persona=row.get("persona") or "a reader", question=row["question"], kind=row.get("kind", ""),
                         answer=row["expected_answer"], key=key, others=others)
    r = client.chat.completions.parse(model=MODEL, response_format=Review,
                                      messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}])
    review = r.choices[0].message.parsed
    trace.record("model", model=MODEL, prompt=prompt, reply=trace.reply_of(review),
                 tokens_in=r.usage.prompt_tokens, tokens_out=r.usage.completion_tokens)
    if review is None:
        trace.record("final check", question=row["question"], keep=False, failed=["no reply"], aside=[])
        return {"keep": False, "failed": ["no reply"], "aside": [], "review": None}, r.usage
    keep, failed, aside = decide(review, corpus)
    trace.record("final check", question=row["question"], keep=keep, failed=failed, aside=aside)
    return {"keep": keep, "failed": failed, "aside": aside, "review": review.model_dump()}, r.usage


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+", help="question files in the corpus's generated folder")
    ap.add_argument("--limit", type=int, default=0, help="check only the first rows of each file: a test before a full run")
    a = ap.parse_args()
    from openai import OpenAI
    mark = setup("final-check")
    corpus, secs = mark.load_corpus()
    client = OpenAI()
    spent = {"in": 0, "out": 0}
    for name in a.files:
        rows = [json.loads(x) for x in open(WORK / name, encoding="utf-8")][:a.limit or None]
        with ThreadPoolExecutor(AT_ONCE) as pool:
            done = list(pool.map(lambda r: check(r, secs, corpus, mark, client), rows))
        out = []
        for row, (res, use) in zip(rows, done):
            spent["in"] += use.prompt_tokens
            spent["out"] += use.completion_tokens
            out.append({"id": row["id"], "file": name, "question": row["question"], **res})
            print(f"{row['id']} {'KEEP' if res['keep'] else 'DROP'} {res['failed'][0][:90] if res['failed'] else ''} | {row['question'][:60]}")
        (WORK / f"final_{'test_' if a.limit else ''}{name}").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in out), encoding="utf-8")
        print(f"{name}: kept {sum(x['keep'] for x in out)} of {len(out)}")
    print(f"{MODEL} tokens: in {spent['in']}, out {spent['out']}; JEV/Sonnet ${mark.spent():.2f}")


if __name__ == "__main__":
    main()
