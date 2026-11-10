# The checker exam (DECISIONS 2026-11-09, "An exam for the checkers; no repair loop"): every reviewed question with its known
# verdicts, so a new or changed checker is scored before it is trusted on new questions. This scores the comparison wording gate
# as it runs today: the exact production prompts, one JEV call per question (wording.request), on every question of
# docs/checker_exam.jsonl. The labels come from two local files joined by ref: two_asks from docs/checker_exam.jsonl, and
# confirmation and hands_values (does the question hand over the answer values, the "gives away its options" fault) from
# docs/checker_exam_v2_labels.jsonl. Per label it prints caught, missed, wrongly flagged and agreement, separately for the
# questions of reviews 1-3 and the 45 blind-labeled ones (cmp4). A label "not stated" leaves that question out of that label.
#   python -m evaluation.writer.exam --dry-run     what it would ask, no call
#   python -m evaluation.writer.exam               every question, paid (JEV; the dry run prints the estimate)
import argparse
import json
import time
from pathlib import Path

from evaluation.writer import wording
from evaluation.writer.wording_measure import CHARS_PER_TOKEN, counts

ROOT = Path(__file__).resolve().parents[2]
EXAM = ROOT / "docs" / "checker_exam.jsonl"                   # local only: quotes local reviews
LABELS = ROOT / "docs" / "checker_exam_v2_labels.jsonl"       # local only
# label -> (file it comes from, how the gate's result reads as 'fault' / 'clear' / 'undecided')
CHECKS = {
    "confirmation": ("labels", lambda r: {"yes": "fault", "no": "clear"}.get(r["confirmation"]["answer"], "undecided")),
    "hands_values": ("labels", lambda r: r["faults"]["options"]["verdict"]),
    "two_asks": ("exam", lambda r: r["faults"]["two_asks"]["verdict"]),
}
NAMES = {"confirmation": "tagged a confirmation question", "hands_values": "hands over the answer values (gives away its options)",
         "two_asks": "asks two questions in one"}
PARTS = ("reviews 1-3", "cmp4")


def part(ref):
    return "cmp4" if ref.startswith("cmp4") else "reviews 1-3"


def read(path):
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def load(exam=None, labels=None):
    """The exam questions with their labels joined by ref. Stops with a plain message when a file is missing, a question has no
    label row, or a label is not yes, no or not stated."""
    exam, labels = exam or EXAM, labels or LABELS
    missing = [str(p) for p in (exam, labels) if not Path(p).exists()]
    if missing:
        raise SystemExit("The checker exam needs these local files (git-ignored, not in the repo): " + ", ".join(missing))
    by_ref = {r["ref"]: r for r in read(labels)}
    rows = []
    for q in read(exam):
        if q["ref"] not in by_ref:
            raise SystemExit(f"{q['ref']} has no row in {labels}")
        lab = by_ref[q["ref"]]
        row = {"ref": q["ref"], "question": q["question"], "part": part(q["ref"]),
               "labels": {name: (lab if src == "labels" else q)[name] for name, (src, _) in CHECKS.items()}}
        for name, value in row["labels"].items():
            if value not in ("yes", "no", "not stated"):
                raise SystemExit(f"{q['ref']}: {name} is {value!r}; a label is yes, no or not stated")
        rows.append(row)
    return rows


def dry_run(rows, out=print):
    chars = 0
    for r in rows:
        state, questions = wording.request(r["question"], wording.METHOD)
        chars += len(json.dumps(state)) + len(json.dumps(questions))
        out(f"== {r['ref']} ({r['part']})  " + ", ".join(f"{k}: {v}" for k, v in r["labels"].items()))
        out(f"state: {json.dumps(state, ensure_ascii=False)}")
        for name, q in questions.items():
            out(f"{name} ({q['type']}): {q['instructions']}")
    tokens = chars // CHARS_PER_TOKEN
    out(f"Would make {len(rows)} JEV calls, about {tokens} input tokens from the text sent (JEV adds its own), about "
        f"${tokens * wording.PRICE / 1e6:.5f} at ${wording.PRICE} per million. Nothing was called.")


def sit(rows, jev, save=None):
    """The gate's answers for every exam question: one JEV call each. Each record is written to `save` as it arrives."""
    done = []
    for r in rows:
        rec = {**r, "result": wording.judge(r["question"], jev, wording.METHOD)}
        done.append(rec)
        if save:
            with open(save, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return done


def score(records):
    """{label: {part: counts}} (wording_measure.counts: caught, missed, false_alarm = wrongly flagged, agree, undecided)."""
    return {name: {p: counts((x["labels"][name], read_as(x["result"])) for x in records
                             if x["part"] == p and x["labels"][name] != "not stated")
                   for p in PARTS}
            for name, (_, read_as) in CHECKS.items()}


def report(records):
    table = score(records)
    lines = []
    for name, by_part in table.items():
        lines += ["", f"{name}: {NAMES[name]}",
                  f"{'questions':14}{'agreement':>12}{'caught':>8}{'missed':>8}{'wrongly flagged':>17}{'undecided':>11}"]
        for p, c in by_part.items():
            lines.append(f"{p:14}{c['agree']:>5} of {c['labeled']:<4}{c['caught']:>8}{c['missed']:>8}{c['false_alarm']:>17}"
                         f"{c['undecided']:>11}")
    tokens = sum(x["result"]["tokens"] for x in records)
    failed = sum(bool(x["result"]["error"]) for x in records)
    lines += ["", f"JEV: {len(records)} calls, {tokens} input tokens, ${tokens * wording.PRICE / 1e6:.4f}, {failed} calls failed"]
    return lines, table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="print the exact requests and the estimate; call nothing")
    a = ap.parse_args()
    rows = load()
    print(f"{len(rows)} exam questions: " + ", ".join(f"{sum(r['part'] == p for r in rows)} {p}" for p in PARTS))
    if a.dry_run:
        dry_run(rows)
        return
    from typesafe_sdk import TypeSafeClient
    from evaluation.env import load_env
    from evaluation.writer import trace
    load_env()
    out = ROOT / "results" / f"{time.strftime('%Y-%m-%d_%H%M%S')}_exam"
    out.mkdir(parents=True)
    print("trace:", trace.start(out, "exam"))
    records = sit(rows, TypeSafeClient(), save=out / "replies.jsonl")
    lines, table = report(records)
    lines.append("prompts: " + ", ".join(wording.prompts.loaded()))
    (out / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "table.json").write_text(json.dumps(table, indent=1), encoding="utf-8")
    print("\n".join(lines))
    print("saved in", out)


if __name__ == "__main__":
    main()
