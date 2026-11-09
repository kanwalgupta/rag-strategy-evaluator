# Answer scores per setup (DECISIONS 2026-11-09): every written answer of the answer step is judged once by the chosen
# judge (faithful? correct / partly / wrong against the key), and the nine setups are compared by the answers a user would
# get. One run per answer was measured to score like the 3-run majority on the 60 labels; because that was one corpus, a
# random share of answers is judged a second time and the report says how often the two verdicts match. The judge reads
# language only; every share, gap and range here is plain Python.
#   python -m evaluation.answer_scores --limit 2 --budget 1     the first 2 questions' answers, to read the trace first
#   python -m evaluation.answer_scores --budget 20              every answer of the answers run
import argparse
import json
import random
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

from evaluation.answers import setups
from evaluation.judge import Spend, judge_row, make_ask
from evaluation.run import ROOT, load_questions, paired_bootstrap
from evaluation.writer import trace
from evaluation.writer.settings import PROFILES

JUDGE = "gemini-4-argon"                              # chosen on the 60 labels (DECISIONS 2026-11-09)
ANSWERS = "results/answers/2026-11-07_222633_fastapi_dev"   # the 675 answers: 75 FastAPI dev questions x 9 setups
REPEAT_SHARE = 0.10                                   # share of answers judged a second time (a setting)
REPEAT_BAR = 0.90                                     # below this match rate the report advises 3 runs (a setting)
AT_ONCE = 8                                           # answers in flight


def load_answers(folder, corpus, split):
    """The answers run, each row with its question's key. A row whose answer failed is kept and counted, never judged."""
    keys = {q["id"]: q for q in load_questions(split, corpus)}
    rows = []
    for i, r in enumerate(map(json.loads, open(ROOT / folder / "answers.jsonl", encoding="utf-8")), 1):
        rows.append({**r, "item": i, "expected_answer": keys[r["id"]]["expected_answer"]})
    return rows


def judge_all(ask, rows, audience, budget, spend, model=JUDGE):
    """One judgment per answer. No new answer starts once the budget is spent; those stay unjudged and are counted."""
    def one(r):
        if r.get("answer") is None or spend.dollars() >= budget:
            return None
        return judge_row(ask, model, r, audience, repeats=1)
    with ThreadPoolExecutor(AT_ONCE) as ex:
        return dict(zip((r["item"] for r in rows), ex.map(one, rows)))


def repeat_check(ask, rows, verdicts, audience, share=REPEAT_SHARE, seed=42, model=JUDGE):
    """A random share of the judged answers, judged again: how often faithful and correct come out the same."""
    judged = [r for r in rows if verdicts.get(r["item"]) and verdicts[r["item"]]["correct"] is not None]
    if not judged:
        return {"n": 0, "faithful_match": None, "correct_match": None}
    sample = random.Random(seed).sample(judged, max(1, round(share * len(judged))))
    with ThreadPoolExecutor(AT_ONCE) as ex:
        again = list(ex.map(lambda r: judge_row(ask, model, r, audience, repeats=1), sample))
    pairs = [(verdicts[r["item"]], v) for r, v in zip(sample, again) if v["correct"] is not None and v["faithful"] is not None]
    if not pairs:
        return {"n": 0, "faithful_match": None, "correct_match": None}
    return {"n": len(pairs), "items": [r["item"] for r in sample],
            "faithful_match": sum(a["faithful"] == b["faithful"] for a, b in pairs) / len(pairs),
            "correct_match": sum(a["correct"] == b["correct"] for a, b in pairs) / len(pairs)}


def good(v):
    """The main answer score: 1 if the answer is both faithful and correct, 0 if not, None if it was not judged."""
    if not v or v["faithful"] is None or v["correct"] is None:
        return None
    return 1 if v["faithful"] == "yes" and v["correct"] == "correct" else 0


def per_setup(rows, verdicts, answerable=None):
    """Each setup's shares over its judged answers (answerable: True / False / None for all questions)."""
    out = []
    for chunking, method in setups():
        mine = [r for r in rows if (r["chunking"], r["method"]) == (chunking, method)
                and (answerable is None or r["answerable"] == answerable)]
        vs = [verdicts.get(r["item"]) for r in mine]
        done = [v for v in vs if good(v) is not None]
        share = lambda test: sum(map(test, done)) / len(done) if done else None
        found = [r["found"] for r in mine if r["found"] is not None]
        out.append({"setup": f"{chunking} + {method}", "answers": len(mine), "judged": len(done),
                    "good": share(lambda v: good(v) == 1), "correct": share(lambda v: v["correct"] == "correct"),
                    "partly": share(lambda v: v["correct"] == "partly"), "wrong": share(lambda v: v["correct"] == "wrong"),
                    "faithful": share(lambda v: v["faithful"] == "yes"),
                    "found": sum(found) / len(found) if found else None})
    return out


def compare_to_best(rows, verdicts, table):
    """The best setup by the main score against each other, on the questions both have judged (paired, as the search
    scores are compared): the gap and the middle 95% of bootstrap gaps. A range that holds 0 means the gap could be luck."""
    scored = [s for s in table if s["good"] is not None]
    if not scored:
        return None, []
    best = max(scored, key=lambda s: s["good"])
    by = defaultdict(dict)
    for r in rows:
        g = good(verdicts.get(r["item"]))
        if g is not None:
            by[f"{r['chunking']} + {r['method']}"][r["id"]] = g
    gaps = []
    for s in scored:
        if s is best:
            continue
        ids = sorted(set(by[best["setup"]]) & set(by[s["setup"]]))
        gap, low, high = paired_bootstrap([by[best["setup"]][i] for i in ids], [by[s["setup"]][i] for i in ids])
        gaps.append({"setup": s["setup"], "questions": len(ids), "gap": gap, "low": low, "high": high,
                     "clearly_worse": low > 0})
    return best["setup"], gaps


def report(rows, verdicts, check, spend, out, folder, model=JUDGE, bar=REPEAT_BAR):
    pct = lambda x: "-" if x is None else f"{x:.0%}"
    missing = sum(1 for r in rows if good(verdicts.get(r["item"])) is None)
    lines = ["# Answer scores per setup", "",
             f"Answers: `{folder}` ({len(rows)} answers); judge `{model}`, one judgment per answer. "
             "Good = faithful and correct (the main score). Found = the answer text was among the passages handed to the writer "
             "(answerable questions only).", ""]
    for title, flag in (("All questions", None), ("Questions the documents answer", True),
                        ("Questions the documents don't answer (traps)", False)):
        table = per_setup(rows, verdicts, flag)
        lines += [f"## {title}", "", "| setup | answers | judged | good | correct | partly | wrong | faithful | found |",
                  "|---|---|---|---|---|---|---|---|---|"]
        lines += [f"| {s['setup']} | {s['answers']} | {s['judged']} | {pct(s['good'])} | {pct(s['correct'])} | {pct(s['partly'])} | "
                  f"{pct(s['wrong'])} | {pct(s['faithful'])} | {pct(s['found'])} |" for s in table]
        lines.append("")
    best, gaps = compare_to_best(rows, verdicts, per_setup(rows, verdicts))
    if best:
        lines += ["## Is the best setup clearly better?", "", f"Best by the main score: **{best}**. Against each other setup on "
                  "the same questions (gap in good answers, 95% range of the bootstrap):", "",
                  "| setup | questions | gap | range | clearly worse |", "|---|---|---|---|---|"]
        lines += [f"| {g['setup']} | {g['questions']} | {g['gap']:+.0%} | {g['low']:+.0%} to {g['high']:+.0%} | "
                  f"{'yes' if g['clearly_worse'] else 'no, could be luck'} |" for g in gaps]
        lines.append("")
    lines += ["## Repeat check", ""]
    if check["n"]:
        lines.append(f"{check['n']} answers judged a second time: faithful the same {pct(check['faithful_match'])}, "
                     f"correct the same {pct(check['correct_match'])}.")
        if min(check["faithful_match"], check["correct_match"]) < bar:
            lines.append(f"**Warning:** below {bar:.0%}. One judgment per answer may not be enough on these documents; "
                         "consider 3 runs per answer with a majority.")
    else:
        lines.append("No answers judged a second time.")
    lines += ["", "## Not judged", "", f"{missing} of {len(rows)} answers have no verdict (a failed answer, a failed judge call, "
              "or the budget reached); they are left out of the shares above.", "", "## Spend", "",
              f"- {model}: ${spend.dollars():.2f}", ""]
    (out / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", default=ANSWERS, help="an answers run folder (python -m evaluation.answers)")
    ap.add_argument("--corpus", default="fastapi")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--limit", type=int, default=0, help="the first n questions' answers only (a sample)")
    ap.add_argument("--repeat-share", type=float, default=REPEAT_SHARE)
    ap.add_argument("--budget", type=float, required=True, help="no new answer is judged once this many dollars are spent")
    a = ap.parse_args()
    rows = load_answers(a.answers, a.corpus, a.split)
    if a.limit:
        keep = list(dict.fromkeys(r["id"] for r in rows))[: a.limit]
        rows = [r for r in rows if r["id"] in keep]
    out = ROOT / "results" / f"{datetime.now():%Y-%m-%d_%H%M%S}_answer_scores"
    out.mkdir(parents=True)
    print("trace:", trace.start(out, "answer_scores"))
    spend = Spend()
    ask = make_ask(spend)
    audience = PROFILES[a.corpus]["audience"]
    verdicts = judge_all(ask, rows, audience, a.budget, spend)
    check = repeat_check(ask, rows, verdicts, audience, a.repeat_share)
    with open(out / "verdicts.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({"item": r["item"], "id": r["id"], "setup": f"{r['chunking']} + {r['method']}",
                                "verdict": verdicts.get(r["item"])}, ensure_ascii=False) + "\n")
    (out / "repeat_check.json").write_text(json.dumps(check, indent=1), encoding="utf-8")
    report(rows, verdicts, check, spend, out, a.answers)
    print(f"saved: {out}  (REPORT.md); spent ${spend.dollars():.2f}")


if __name__ == "__main__":
    main()
