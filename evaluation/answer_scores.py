# Answer scores per setup (DECISIONS 2026-11-09): every written answer of the answer step is judged once by the chosen
# judge (faithful? correct / partly / wrong against the key), and the nine setups are compared by the answers a user would
# get. One run per answer was measured to score like the 3-run majority on the 60 labels; because that was one corpus, a
# random share of answers is judged a second time and the report says how often the two verdicts match. That is the fast
# mode; the full mode judges every answer 3 times and the majority counts (Marina, PR #3: a fast and a full mode). The judge
# reads language only; every share, gap and range here is plain Python.
#   python -m evaluation.answer_scores --limit 2 --budget 1     the first 2 questions' answers, to read the trace first
#   python -m evaluation.answer_scores --budget 20              every answer of the answers run
#   python -m evaluation.answer_scores --resume results/<run> --estimate    what a resumed run would judge and cost (free)
#   python -m evaluation.answer_scores --resume results/<run> --budget 6    judge only what that run is missing
#   python -m evaluation.answer_scores --mode full --estimate                 3 judgments per answer: what it would cost
import argparse
import json
import random
import sys
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

from evaluation.answers import setups
from evaluation.judge import PRICES, AccountError, Spend, judge_row, make_ask
from evaluation.run import ROOT, load_questions, paired_bootstrap
from evaluation.writer import trace
from evaluation.writer.settings import PROFILES

JUDGE = "gemini-4-argon"                              # chosen on the 60 labels (DECISIONS 2026-11-09)
ANSWERS = "results/answers/2026-11-07_222633_fastapi_dev"   # the 675 answers: 75 FastAPI dev questions x 9 setups
MODES = {"fast": 1, "full": 3}                       # judgments per answer; full takes the majority (a setting)
REPEAT_SHARE = 0.10                                   # share of answers judged a second time (a setting)
REPEAT_BAR = 0.90                                     # below this match rate the report advises 3 runs (a setting)
AT_ONCE = 8                                           # answers in flight
COST_PER_ANSWER = 0.0222                              # one judgment (2 calls), measured: $11.96 for 1,080 Argon calls, 2026-11-09


def load_answers(folder, corpus, split):
    """The answers run, each row with its question's key. A row whose answer failed is kept and counted, never judged."""
    keys = {q["id"]: q for q in load_questions(split, corpus)}
    rows = []
    for i, r in enumerate(map(json.loads, open(ROOT / folder / "answers.jsonl", encoding="utf-8")), 1):
        rows.append({**r, "item": i, "expected_answer": keys[r["id"]]["expected_answer"]})
    return rows


def saved(path, repeats=1):
    """Verdicts already paid for, from a run's file: item -> verdict. Only complete ones count (both checks answered, with
    at least `repeats` judgments); the last line for an item wins. A missing file is an empty start."""
    done = {}
    if path.exists():
        for line in map(json.loads, open(path, encoding="utf-8")):
            if good(line["verdict"]) is not None and len(line["verdict"].get("runs", [1])) >= repeats:
                done[line["item"]] = line["verdict"]
    return done


def saver(path, rows):
    """Appends one verdict line the moment it arrives, so a crash or a stop loses nothing that was paid for."""
    lock, by_item = threading.Lock(), {r["item"]: r for r in rows}

    def save(v):
        r = by_item[v["item"]]
        line = json.dumps({"item": r["item"], "id": r["id"], "setup": f"{r['chunking']} + {r['method']}", "verdict": v},
                          ensure_ascii=False)
        with lock, open(path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    return save


def judge_each(ask, rows, audience, budget, spend, stopped, done, save, model, repeats=1):
    """One judgment per row, in parallel. Rows in `done` are not asked again. No new row starts once the budget is spent or
    the provider refused the account (`stopped` gets its reason); those rows stay unjudged and are counted."""
    def one(r):
        if r["item"] in done:
            return done[r["item"]]
        if r.get("answer") is None or stopped or spend.dollars() >= budget:
            return None
        try:
            v = judge_row(ask, model, r, audience, repeats=repeats)
        except AccountError as e:
            stopped.append(str(e))
            return None
        if save and good(v) is not None:
            save(v)
        return v
    with ThreadPoolExecutor(AT_ONCE) as ex:
        return dict(zip((r["item"] for r in rows), ex.map(one, rows)))


def judge_all(ask, rows, audience, budget, spend, model=JUDGE, done=None, save=None, stopped=None, repeats=1):
    """`repeats` judgments per answer (the majority counts); `done` holds verdicts already paid for (a resumed run)."""
    return judge_each(ask, rows, audience, budget, spend, [] if stopped is None else stopped, done or {}, save, model,
                      repeats)


def repeat_check(ask, rows, verdicts, audience, share=REPEAT_SHARE, seed=42, model=JUDGE, budget=float("inf"), spend=None,
                 done=None, save=None, stopped=None):
    """A random share of the judged answers, judged again: how often faithful and correct come out the same. The sample
    depends only on the seed and the judged answers, so a resumed run picks the same answers and reuses `done`."""
    judged = [r for r in rows if good(verdicts.get(r["item"])) is not None]
    if not judged:
        return {"n": 0, "faithful_match": None, "correct_match": None}
    sample = random.Random(seed).sample(judged, max(1, round(share * len(judged))))
    again = judge_each(ask, sample, audience, budget, spend or Spend(), [] if stopped is None else stopped, done or {}, save,
                       model)
    pairs = [(verdicts[r["item"]], again[r["item"]]) for r in sample if good(again[r["item"]]) is not None]
    if not pairs:
        return {"n": 0, "faithful_match": None, "correct_match": None}
    return {"n": len(pairs), "of": len(sample), "items": [r["item"] for r in sample],
            "faithful_match": sum(a["faithful"] == b["faithful"] for a, b in pairs) / len(pairs),
            "correct_match": sum(a["correct"] == b["correct"] for a, b in pairs) / len(pairs)}


def folder_spend(out):
    """Every dollar spent in a run folder, from the token counts in all its traces (a resumed run adds a trace file)."""
    spend = Spend()
    for path in sorted((out / "traces").glob("*.jsonl")):
        for line in map(json.loads, open(path, encoding="utf-8")):
            if line.get("event") == "judge" and line.get("model") in PRICES:
                spend.add(line["model"], line.get("tokens_in") or 0, line.get("tokens_out") or 0)
    return spend


def estimate(rows, done, repeats_done, share=REPEAT_SHARE, mode="fast"):
    """Answers still to judge, repeat-check answers still to judge (fast mode only), and the expected cost: judgments to
    make x the measured cost of one (two calls)."""
    todo = sum(1 for r in rows if r.get("answer") is not None and r["item"] not in done)
    judged_after = sum(1 for r in rows if r.get("answer") is not None)
    repeats = max(0, round(share * judged_after) - len(repeats_done)) if mode == "fast" else 0
    return todo, repeats, (todo * MODES[mode] + repeats) * COST_PER_ANSWER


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


def how_judged(mode):
    if mode == "fast":
        return "one judgment per answer (fast mode)"
    return f"{MODES[mode]} judgments per answer, the majority counts (full mode)"


def report(rows, verdicts, check, spend, out, folder, model=JUDGE, bar=REPEAT_BAR, stopped=None, mode="fast"):
    pct = lambda x: "-" if x is None else f"{x:.0%}"
    missing = sum(1 for r in rows if good(verdicts.get(r["item"])) is None)
    lines = ["# Answer scores per setup", ""]
    if stopped:
        lines += ["## Stopped early", "", f"The provider refused the account: `{stopped[0][:300]}`", "",
                  f"Every verdict paid for is kept. After fixing the account: `python -m evaluation.answer_scores --resume "
                  f"{out.relative_to(ROOT).as_posix() if out.is_relative_to(ROOT) else out} --estimate`, then the same "
                  "with `--budget`.", ""]
    lines += [
             f"Answers: `{folder}` ({len(rows)} answers); judge `{model}`, {how_judged(mode)}. "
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
    if mode != "fast":
        judged = [v for v in (verdicts.get(r["item"]) for r in rows) if good(v) is not None]
        same = sum(1 for v in judged if v["same_every_run"]) / len(judged) if judged else None
        lines += ["## The judge against itself", "", f"Same faithful and correct verdict in all {MODES[mode]} runs: "
                  f"{pct(same)} of {len(judged)} judged answers.", ""]
    lines += ["## Repeat check", ""]
    if mode != "fast":
        lines.append("Not run in full mode: every answer is already judged several times.")
    elif check["n"]:
        of = f" (of {check['of']} picked)" if check.get("of", check["n"]) != check["n"] else ""
        lines.append(f"{check['n']} answers judged a second time{of}: faithful the same {pct(check['faithful_match'])}, "
                     f"correct the same {pct(check['correct_match'])}.")
        if min(check["faithful_match"], check["correct_match"]) < bar:
            lines.append(f"**Warning:** below {bar:.0%}. One judgment per answer may not be enough on these documents; "
                         "consider 3 runs per answer with a majority.")
    else:
        lines.append("No answers judged a second time.")
    lines += ["", "## Not judged", "", f"{missing} of {len(rows)} answers have no verdict (a failed answer, a failed judge call, "
              "or the budget reached); they are left out of the shares above.", "", "## Spend", "",
              f"- {model}: ${spend.dollars():.2f} (every run in this folder, from the traces' token counts)", ""]
    (out / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", default=ANSWERS, help="an answers run folder (python -m evaluation.answers)")
    ap.add_argument("--corpus", default="fastapi")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--limit", type=int, default=0, help="the first n questions' answers only (a sample)")
    ap.add_argument("--repeat-share", type=float, default=REPEAT_SHARE)
    ap.add_argument("--mode", choices=sorted(MODES), default="fast",
                    help="fast: one judgment per answer plus the repeat check; full: 3 judgments per answer, majority")
    ap.add_argument("--budget", type=float, help="no new answer is judged once this run has spent this many dollars")
    ap.add_argument("--resume", help="an earlier answer_scores folder: its saved verdicts are kept, only the rest is judged")
    ap.add_argument("--estimate", action="store_true", help="print what would be judged and its cost, call nothing")
    a = ap.parse_args()
    if a.resume:                                           # the settings the folder was started with win over the defaults
        out = Path(a.resume) if Path(a.resume).is_absolute() else ROOT / a.resume
        if (out / "run.json").exists():
            vars(a).update({k: v for k, v in json.loads((out / "run.json").read_text(encoding="utf-8")).items()})
    else:
        out = ROOT / "results" / f"{datetime.now():%Y-%m-%d_%H%M%S}_answer_scores"
    rows = load_answers(a.answers, a.corpus, a.split)
    if a.limit:
        keep = list(dict.fromkeys(r["id"] for r in rows))[: a.limit]
        rows = [r for r in rows if r["id"] in keep]
    done, repeats_done = saved(out / "verdicts.jsonl", MODES[a.mode]), saved(out / "repeat_verdicts.jsonl")
    todo, repeats, dollars = estimate(rows, done, repeats_done, a.repeat_share, a.mode)
    print(f"{len(done)} answers already judged; to judge: {todo} answers + about {repeats} repeat-check answers, "
          f"about ${dollars:.2f} at ${COST_PER_ANSWER} per judgment, {a.mode} mode")
    if a.estimate:
        return
    if a.budget is None:
        sys.exit("--budget is needed for a paid run")
    out.mkdir(parents=True, exist_ok=True)
    if not a.resume:
        (out / "run.json").write_text(json.dumps({k: getattr(a, k) for k in ("answers", "corpus", "split", "limit",
                                                                           "repeat_share", "mode")}, indent=1), encoding="utf-8")
    print("trace:", trace.start(out, "answer_scores"))
    spend, stopped = Spend(), []
    ask = make_ask(spend)
    audience = PROFILES[a.corpus]["audience"]
    verdicts = judge_all(ask, rows, audience, a.budget, spend, done=done, save=saver(out / "verdicts.jsonl", rows),
                         stopped=stopped, repeats=MODES[a.mode])
    check = {"n": 0, "faithful_match": None, "correct_match": None}
    if not stopped and a.mode == "fast":
        check = repeat_check(ask, rows, verdicts, audience, a.repeat_share, budget=a.budget, spend=spend, done=repeats_done,
                             save=saver(out / "repeat_verdicts.jsonl", rows), stopped=stopped)
    (out / "repeat_check.json").write_text(json.dumps(check, indent=1), encoding="utf-8")
    report(rows, verdicts, check, folder_spend(out), out, a.answers, stopped=stopped, mode=a.mode)
    print(f"saved: {out}  (REPORT.md); this run spent ${spend.dollars():.2f}")
    if stopped:
        sys.exit(f"STOPPED: the provider refused the account: {stopped[0][:300]}")


if __name__ == "__main__":
    main()
