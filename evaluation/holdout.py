# The judge measured on answers it was never chosen or tuned on (Marina, PR #4; DECISIONS 2026-11-10).
#   python -m evaluation.holdout [--verdicts results/<answer_scores run>]
# Kanwal's labels on the 20 hold-out answers (evaluation.label --set holdout) are compared with the verdicts the judge
# already gave those answers in the answer-scores run (one judgment per answer, as the product runs it). No API call.
# The order is enforced: the comparison refuses to run until all 20 labels exist and the labels file is committed with
# no change since, so the labels are final before anyone sees the judge's verdicts on them.
import argparse
import json
import math
import subprocess
from datetime import datetime

from evaluation.label import HOLDOUT
from evaluation.run import ROOT, new_folder, shown

VERDICTS = ROOT / "results" / "2026-11-09_153031_answer_scores"   # the answer-scores run behind the published answer scores


def frozen(path):
    """Why the labels are not final yet, or "" when the file is committed with no change since."""
    rel = path.relative_to(ROOT).as_posix()
    tracked = subprocess.run(["git", "ls-files", "--error-unmatch", rel], cwd=ROOT, capture_output=True).returncode == 0
    if not tracked:
        return f"{rel} is not committed yet"
    changed = subprocess.run(["git", "status", "--porcelain", "--", rel], cwd=ROOT, capture_output=True, text=True).stdout
    return f"{rel} has changes not committed" if changed.strip() else ""


def final_labels(path, n):
    """The last line per item wins (a later click or an agreed change), as for the 60."""
    labels = {}
    for r in map(json.loads, open(path, encoding="utf-8")):
        labels[r["item"]] = (r["faithful"], r["correct"])
    missing = sorted(set(range(1, n + 1)) - set(labels))
    return labels, missing


def wilson(k, n, z=1.96):
    """95% range of a share k of n (Wilson): honest for small n, unlike plus or minus a fixed number."""
    if not n:
        return None, None
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def judged_items(rows, verdicts):
    """item -> the judge's verdict, matched on question id and setup; an answer it never judged is left out."""
    by = {(v["id"], v["setup"]): v["verdict"] for v in verdicts}
    out = {}
    for r in rows:
        v = by.get((r["id"], f"{r['chunking']} + {r['method']}"))
        if v and v.get("faithful") is not None and v.get("correct") is not None:
            out[r["item"]] = {"faithful": v["faithful"], "correct": v["correct"]}
    return out


def counts(judged, labels, items):
    """Plain counts for the report: agreement on each check, and the catch and pass rates."""
    pairs = [(labels[i], judged[i]) for i in items]
    f_ok = sum(h[0] == j["faithful"] for h, j in pairs)
    c_ok = sum(h[1] == j["correct"] for h, j in pairs)
    unf = [(h, j) for h, j in pairs if h[0] == "no"]
    fai = [(h, j) for h, j in pairs if h[0] == "yes"]
    notc = [(h, j) for h, j in pairs if h[1] != "correct"]
    cor = [(h, j) for h, j in pairs if h[1] == "correct"]
    return {"n": len(pairs), "faithful_agree": f_ok, "correct_agree": c_ok,
            "unfaithful_caught": (sum(j["faithful"] == "no" for _, j in unf), len(unf)),
            "faithful_passed": (sum(j["faithful"] == "yes" for _, j in fai), len(fai)),
            "not_correct_caught": (sum(j["correct"] != "correct" for _, j in notc), len(notc)),
            "correct_passed": (sum(j["correct"] == "correct" for _, j in cor), len(cor))}


def share(k, n):
    low, high = wilson(k, n)
    return f"{k} of {n}" + (f" ({k / n:.0%}, range {low:.0%}-{high:.0%})" if n else "")


def report_text(rows, judged, labels, verdicts_folder):
    groups = [(f"All {len(rows)}", [r["item"] for r in rows]),
              ("Fresh questions (never among the 60)", [r["item"] for r in rows if r["fresh_question"]]),
              ("Trap questions, another setup's answer", [r["item"] for r in rows if not r["fresh_question"]])]
    lines = ["# The judge on 20 answers it was not chosen or tuned on", "",
             f"Kanwal's final labels (`{shown(HOLDOUT['labels']).as_posix()}`, committed before this comparison) "
             f"against the verdicts the judge gave in `{shown(verdicts_folder).as_posix()}` (one judgment per "
             "answer). Ranges are 95% (Wilson); with 20 answers one disagreement moves agreement by 5 points.", ""]
    for title, items in groups:
        items = [i for i in items if i in judged and i in labels]
        c = counts(judged, labels, items)
        lines += [f"## {title}", "",
                  f"- Faithful agreement: {share(c['faithful_agree'], c['n'])}",
                  f"- Correct agreement: {share(c['correct_agree'], c['n'])}",
                  f"- Unfaithful answers caught: {share(*c['unfaithful_caught'])}; faithful answers passed: "
                  f"{share(*c['faithful_passed'])}",
                  f"- Partly-correct or wrong answers caught: {share(*c['not_correct_caught'])}; correct answers passed: "
                  f"{share(*c['correct_passed'])}", ""]
    left = [r["item"] for r in rows if r["item"] not in judged]
    if left:
        lines += [f"Not judged in that run (left out above): items {', '.join(map(str, left))}.", ""]
    lines += ["For comparison, on the 60 labels it was chosen and tuned on: faithful 93%, correct 88% "
              "(results/2026-11-09_133748_judge)."]
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--verdicts", default=str(VERDICTS), help="the answer-scores results folder whose verdicts to compare")
    a = ap.parse_args(argv)
    rows = [json.loads(line) for line in open(HOLDOUT["sample"], encoding="utf-8")]
    if not HOLDOUT["labels"].exists():
        raise SystemExit("No hold-out labels yet: python -m evaluation.label --set holdout")
    labels, missing = final_labels(HOLDOUT["labels"], HOLDOUT["n"])
    if missing:
        raise SystemExit(f"Not every answer is labeled yet (missing items {missing}): the labels must be final first.")
    why = frozen(HOLDOUT["labels"])
    if why:
        raise SystemExit(f"The labels are not frozen: {why}. Commit them first, then compare.")
    folder = (ROOT / a.verdicts).resolve()
    lines = [x for x in open(folder / "verdicts.jsonl", encoding="utf-8") if x.strip()]
    verdicts = []
    for number, line in enumerate(lines, 1):
        try:
            verdicts.append(json.loads(line))
        except json.JSONDecodeError:
            if number < len(lines):
                raise SystemExit(f"verdicts.jsonl line {number} is not valid JSON.") from None
            print("The last line of verdicts.jsonl is half-written (an interrupted run); it is left out.")
    judged = judged_items(rows, verdicts)
    text = report_text(rows, judged, labels, folder)
    out = new_folder(ROOT / "results", f"{datetime.now():%Y-%m-%d_%H%M%S}_judge_holdout")
    (out / "REPORT.md").write_text(text, encoding="utf-8")
    print(text)
    print(f"Saved: {shown(out)}  ({len(verdicts)} verdicts read, {len(judged)} of {len(rows)} answers matched)")


if __name__ == "__main__":
    main()
