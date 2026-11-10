# How well do the wording checks for comparison questions agree with the reviews? (DECISIONS 2026-11-09, "Comparison-question
# checks by several narrow angles": first measured against one broad question per fault, on the comparison questions already
# reviewed.) The reference file holds every reviewed comparison question with each fault as the reviewer stated it, in the
# reviewer's own words (yes, no, or not stated); a fault not stated for a row leaves that row out of that fault's count. Both
# versions, one broad question and the angles, are asked of every row, and the report counts agreement with the review per fault
# and per version, each angle alone too, and JEV's cost. Nothing here changes the gate (wording.METHOD).
#   python -m evaluation.writer.wording_measure --dry-run --limit 1   the exact requests, no call
#   python -m evaluation.writer.wording_measure --limit 2             2 questions, paid (JEV)
#   python -m evaluation.writer.wording_measure                       every labeled question, paid (JEV)
import argparse
import json
import time
from pathlib import Path

from evaluation.writer import wording

ROOT = Path(__file__).resolve().parent.parent.parent
REFERENCE = Path(__file__).resolve().parents[2] / "docs" / "comparison_wording_reference.jsonl"   # local only: quotes local reviews
VERSIONS = ("single", "angles")
CHARS_PER_TOKEN = 4                                   # rough, for the estimate only; JEV's own instructions are not counted


def load(path):
    """The reference rows that carry a review label for at least one fault, in file order."""
    rows = [json.loads(line) for line in open(path, encoding="utf-8")]
    for r in rows:
        for f in wording.NAMES:
            if r[f] not in ("yes", "no", "not stated"):
                raise ValueError(f"{r['ref']}: {f} is {r[f]!r}; a label is yes, no or not stated")
    return rows, [r for r in rows if any(r[f] != "not stated" for f in wording.NAMES)]


def estimate(rows):
    """(calls, tokens, dollars) for asking both versions of these rows, from the characters sent."""
    chars = 0
    for r in rows:
        for v in VERSIONS:
            state, questions = wording.request(r["question"], v)
            chars += len(json.dumps(state)) + len(json.dumps(questions))
    tokens = chars // CHARS_PER_TOKEN
    return len(rows) * len(VERSIONS), tokens, tokens * wording.PRICE / 1e6


def dry_run(rows, out=print):
    for r in rows:
        out(f"== {r['ref']}  options: {r['options']}, two asks: {r['two_asks']}")
        for v in VERSIONS:
            state, questions = wording.request(r["question"], v)
            out(f"-- {v}: one JEV call")
            out(f"state: {json.dumps(state, ensure_ascii=False)}")
            for name, q in questions.items():
                out(f"{name} ({q['type']}): {q['instructions']}")
    calls, tokens, dollars = estimate(rows)
    out(f"Would make {calls} JEV calls, about {tokens} input tokens from the text sent (JEV adds its own), about ${dollars:.5f} "
        f"at ${wording.PRICE} per million. Nothing was called.")


def measure(rows, jev, save=None):
    """Both versions for every row. Returns one record per row: its labels and each version's judged result. Each record is
    written to `save` as it arrives, so nothing is paid for twice if a run stops."""
    done = []
    for r in rows:
        rec = {"ref": r["ref"], "question": r["question"], "labels": {f: r[f] for f in wording.NAMES},
               "results": {v: wording.judge(r["question"], jev, v) for v in VERSIONS}}
        done.append(rec)
        if save:
            with open(save, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return done


def counts(pairs):
    """pairs of (review label 'yes'/'no', check verdict 'fault'/'clear'/'undecided') -> counts. An undecided check agrees with
    nothing: it is counted on its own, never as a pass or a fail."""
    c = {"labeled": 0, "agree": 0, "caught": 0, "missed": 0, "false_alarm": 0, "cleared": 0, "undecided": 0}
    for label, verdict in pairs:
        c["labeled"] += 1
        if verdict == "undecided":
            c["undecided"] += 1
        elif label == "yes":
            c["caught" if verdict == "fault" else "missed"] += 1
        else:
            c["false_alarm" if verdict == "fault" else "cleared"] += 1
    c["agree"] = c["caught"] + c["cleared"]
    return c


def angle_verdict(a):
    return {"yes": "fault", "no": "clear"}.get(a["answer"], "undecided")


def report(records):
    """Agreement with the review per fault: each version, then each angle alone. Returns (lines, table)."""
    table = {}
    for f, name in wording.NAMES.items():
        labeled = [x for x in records if x["labels"][f] != "not stated"]
        rows = {v: counts((x["labels"][f], x["results"][v]["faults"][f]["verdict"]) for x in labeled) for v in VERSIONS}
        for a in wording.ANGLES[f]:
            rows[f"angle {a}"] = counts((x["labels"][f], angle_verdict(x["results"]["angles"]["faults"][f]["angles"][a])) for x in labeled)
        table[f] = rows
    lines = []
    for f, rows in table.items():
        yes = sum(x["labels"][f] == "yes" for x in records)
        no = sum(x["labels"][f] == "no" for x in records)
        lines += ["", f"{wording.NAMES[f]}: {yes} questions the review names it in, {no} it says are fine",
                  f"{'version':14}{'agree':>9}{'caught':>8}{'missed':>8}{'false alarm':>13}{'cleared':>9}{'undecided':>11}"]
        for v, c in rows.items():
            lines.append(f"{v:14}{c['agree']:>4} of {c['labeled']:<2}{c['caught']:>8}{c['missed']:>8}{c['false_alarm']:>13}"
                         f"{c['cleared']:>9}{c['undecided']:>11}")
    tokens = {v: sum(x["results"][v]["tokens"] for x in records) for v in VERSIONS}
    errors = {v: sum(bool(x["results"][v]["error"]) for x in records) for v in VERSIONS}
    lines += ["", "JEV: " + "; ".join(f"{v} {len(records)} calls, {tokens[v]} input tokens, ${tokens[v] * wording.PRICE / 1e6:.4f}, "
                                      f"{errors[v]} calls failed" for v in VERSIONS)]
    return lines, table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", default=str(REFERENCE))
    ap.add_argument("--limit", type=int, default=0, help="only the first N labeled questions")
    ap.add_argument("--dry-run", action="store_true", help="print the exact requests and the estimate; call nothing")
    a = ap.parse_args()
    every, rows = load(a.reference)
    rows = rows[:a.limit] if a.limit else rows
    print(f"{len(every)} reviewed comparison questions, {len(rows)} with a review label used here")
    if a.dry_run:
        dry_run(rows)
        return
    from typesafe_sdk import TypeSafeClient
    from evaluation.env import load_env
    from evaluation.writer import trace
    load_env()
    out = ROOT / "results" / f"{time.strftime('%Y-%m-%d_%H%M%S')}_wording"
    out.mkdir(parents=True)
    print("trace:", trace.start(out, "wording_measure"))
    records = measure(rows, TypeSafeClient(), save=out / "replies.jsonl")
    lines, table = report(records)
    lines.append("prompts: " + ", ".join(wording.prompts.loaded()))
    (out / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "table.json").write_text(json.dumps(table, indent=1), encoding="utf-8")
    print("\n".join(lines))
    print("saved in", out)


if __name__ == "__main__":
    main()
