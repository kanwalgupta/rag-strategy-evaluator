# Answer scores per setup (DECISIONS 2026-11-09): every written answer of the answer step is judged once by the chosen
# judge (faithful? correct / partly / wrong against the key), and the nine setups are compared by the answers a user would
# get. One run per answer was measured to score like the 3-run majority on the 60 labels; because that was one corpus, a
# random share of answers is judged a second time and the report says how often the two verdicts match (--judge-runs 1, the
# default); --judge-runs 3 judges every answer 3 times and the majority counts, with no repeat check (DECISIONS 2026-11-09,
# "Judgments per answer"; not to be confused with the run's fast / full mode, evaluation.run --mode). The judge reads
# language only; every share, gap and range here is plain Python. The full mode of evaluation.run calls score() with a
# config's judge model, prompts and settings; the constants below are the defaults.
#   python -m evaluation.answer_scores --limit 2 --budget 1     the first 2 questions' answers, to read the trace first
#   python -m evaluation.answer_scores --budget 20              every answer of the answers run
#   python -m evaluation.answer_scores --resume results/<run> --estimate    what a resumed run would judge and cost (free)
#   python -m evaluation.answer_scores --resume results/<run> --budget 6    judge only what that run is missing
#   python -m evaluation.answer_scores --judge-runs 3 --estimate              3 judgments per answer: what it would cost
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
from evaluation.config import valid_runs
from evaluation.judge import PRICES, AccountError, Spend, judge_row, make_ask
from evaluation.run import ROOT, load_questions, paired_bootstrap
from evaluation.writer import trace
from evaluation.writer.settings import PROFILES

JUDGE = "gemini-4-argon"                              # chosen on the 60 labels (DECISIONS 2026-11-09)
ANSWERS = "results/answers/2026-11-07_222633_fastapi_dev"   # the 675 answers: 75 FastAPI dev questions x 9 setups
JUDGE_RUNS = 1                                        # judgments per answer: 1 plus the repeat check, or 3 with a majority (a setting)
RUNS_OF_OLD_MODE = {"fast": 1, "full": 3}             # a run.json saved before that option's rename holds "mode"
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
    at least `repeats` judgments); the last line for an item wins. A missing file is an empty start. A line a crash cut off
    (no newline at its end) is not a verdict: that answer is judged again."""
    done = {}
    if path.exists():
        for line in finished_lines(path):
            if good(line["verdict"]) is not None and len(line["verdict"].get("runs", [1])) >= repeats:
                done[line["item"]] = line["verdict"]
    return done


def finished_lines(path):
    """A JSONL file's lines that end in a newline, read as JSON: the piece after the last newline may be half written."""
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n")[:-1] if line.strip()]


def saver(path, rows):
    """Appends one verdict line the moment it arrives, so a crash or a stop loses nothing that was paid for. A line a crash
    left half written is cut off first, so the next verdict starts on a line of its own."""
    lock, by_item = threading.Lock(), {r["item"]: r for r in rows}
    if path.exists():
        raw = path.read_bytes()
        if raw and not raw.endswith(b"\n"):
            path.write_bytes(raw[:raw.rfind(b"\n") + 1])

    def save(v):
        r = by_item[v["item"]]
        line = json.dumps({"item": r["item"], "id": r["id"], "setup": f"{r['chunking']} + {r['method']}", "verdict": v},
                          ensure_ascii=False)
        with lock, open(path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    return save


def judge_each(ask, rows, audience, budget, spend, stopped, done, save, model, repeats=1, prompts=None):
    """One judgment per row, in parallel. Rows in `done` are not asked again. No new row starts once the budget is spent or
    the provider refused the account (`stopped` gets its reason); those rows stay unjudged and are counted."""
    def one(r):
        if r["item"] in done:
            return done[r["item"]]
        if r.get("answer") is None or stopped or spend.dollars() >= budget:
            return None
        try:
            v = judge_row(ask, model, r, audience, repeats=repeats, prompts=prompts)
        except AccountError as e:
            stopped.append(str(e))
            return None
        if save and good(v) is not None:
            save(v)
        return v
    with ThreadPoolExecutor(AT_ONCE) as ex:
        return dict(zip((r["item"] for r in rows), ex.map(one, rows)))


def judge_all(ask, rows, audience, budget, spend, model=JUDGE, done=None, save=None, stopped=None, repeats=1, prompts=None):
    """`repeats` judgments per answer (the majority counts); `done` holds verdicts already paid for (a resumed run).
    prompts = (faithful, correct) prompt files; default: judge.py's."""
    return judge_each(ask, rows, audience, budget, spend, [] if stopped is None else stopped, done or {}, save, model,
                      repeats, prompts)


def repeat_check(ask, rows, verdicts, audience, share=REPEAT_SHARE, seed=42, model=JUDGE, budget=float("inf"), spend=None,
                 done=None, save=None, stopped=None, prompts=None):
    """A random share of the judged answers, judged again: how often faithful and correct come out the same. The sample
    depends only on the seed and the judged answers, so a resumed run picks the same answers and reuses `done`."""
    judged = [r for r in rows if good(verdicts.get(r["item"])) is not None]
    if not judged:
        return {"n": 0, "faithful_match": None, "correct_match": None}
    sample = random.Random(seed).sample(judged, max(1, round(share * len(judged))))
    again = judge_each(ask, sample, audience, budget, spend or Spend(), [] if stopped is None else stopped, done or {}, save,
                       model, prompts=prompts)
    pairs = [(verdicts[r["item"]], again[r["item"]]) for r in sample if good(again[r["item"]]) is not None]
    if not pairs:
        return {"n": 0, "faithful_match": None, "correct_match": None}
    return {"n": len(pairs), "of": len(sample), "items": [r["item"] for r in sample],
            "faithful_match": sum(a["faithful"] == b["faithful"] for a, b in pairs) / len(pairs),
            "correct_match": sum(a["correct"] == b["correct"] for a, b in pairs) / len(pairs)}


def folder_spend(out):
    """Every dollar spent in a run folder, from the token counts in all its traces (a resumed run adds a trace file). A line
    a crash cut off has no token counts yet and is skipped."""
    spend = Spend()
    for path in sorted((out / "traces").glob("*.jsonl")):
        for line in finished_lines(path):
            if line.get("event") == "judge" and line.get("model") in PRICES:
                spend.add(line["model"], line.get("tokens_in") or 0, line.get("tokens_out") or 0)
    return spend


def estimate(rows, done, repeats_done, share=REPEAT_SHARE, runs=JUDGE_RUNS, cost=COST_PER_ANSWER):
    """Answers still to judge, repeat-check answers still to judge (one judgment per answer only), and the expected cost:
    judgments to make x the cost of one (two calls; measured with gemini-4-argon)."""
    todo = sum(1 for r in rows if r.get("answer") is not None and r["item"] not in done)
    judged_after = sum(1 for r in rows if r.get("answer") is not None)
    picked = max(1, round(share * judged_after)) if judged_after else 0     # as repeat_check picks: at least one
    repeats = max(0, picked - len(repeats_done)) if runs == 1 else 0
    return todo, repeats, (todo * runs + repeats) * cost


def good(v):
    """The main answer score: 1 if the answer is both faithful and correct, 0 if not, None if it was not judged."""
    if not v or v["faithful"] is None or v["correct"] is None:
        return None
    return 1 if v["faithful"] == "yes" and v["correct"] == "correct" else 0


def per_setup(rows, verdicts, answerable=None, chosen=None):
    """Each setup's shares over its judged answers (answerable: True / False / None for all questions). chosen = the
    (chunking, method) setups compared; default: all nine."""
    out = []
    for chunking, method in chosen or setups():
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


def how_judged(runs):
    if runs == 1:
        return "one judgment per answer, plus the repeat check"
    return f"{runs} judgments per answer, the majority counts"


def report_text(rows, verdicts, check, spend, out, folder, model=JUDGE, bar=REPEAT_BAR, stopped=None, runs=JUDGE_RUNS,
                chosen=None, resume=None):
    """REPORT.md's text. chosen: see per_setup. resume = how to finish a stopped run (default: answer_scores --resume)."""
    pct = lambda x: "-" if x is None else f"{x:.0%}"
    missing = sum(1 for r in rows if good(verdicts.get(r["item"])) is None)
    lines = ["# Answer scores per setup", ""]
    if stopped:
        where = out.relative_to(ROOT).as_posix() if out.is_relative_to(ROOT) else out
        resume = resume or f"`python -m evaluation.answer_scores --resume {where} --estimate`, then the same with `--budget`"
        lines += ["## Stopped early", "", f"The provider refused the account: `{stopped[0][:300]}`", "",
                  f"Every verdict paid for is kept. After fixing the account: {resume}.", ""]
    lines += [
             f"Answers: `{folder}` ({len(rows)} answers); judge `{model}`, {how_judged(runs)}. "
             "Good = faithful and correct (the main score). Found = the answer text was among the passages handed to the writer "
             "(answerable questions only).", ""]
    for title, flag in (("All questions", None), ("Questions the documents answer", True),
                        ("Questions the documents don't answer (traps)", False)):
        table = per_setup(rows, verdicts, flag, chosen)
        lines += [f"## {title}", "", "| setup | answers | judged | good | correct | partly | wrong | faithful | found |",
                  "|---|---|---|---|---|---|---|---|---|"]
        lines += [f"| {s['setup']} | {s['answers']} | {s['judged']} | {pct(s['good'])} | {pct(s['correct'])} | {pct(s['partly'])} | "
                  f"{pct(s['wrong'])} | {pct(s['faithful'])} | {pct(s['found'])} |" for s in table]
        lines.append("")
    best, gaps = compare_to_best(rows, verdicts, per_setup(rows, verdicts, None, chosen))
    if best:
        lines += ["## Is the best setup clearly better?", "", f"Best by the main score: **{best}**. Against each other setup on "
                  "the same questions (gap in good answers, 95% range of the bootstrap):", "",
                  "| setup | questions | gap | range | clearly worse |", "|---|---|---|---|---|"]
        lines += [f"| {g['setup']} | {g['questions']} | {g['gap']:+.0%} | {g['low']:+.0%} to {g['high']:+.0%} | "
                  f"{'yes' if g['clearly_worse'] else 'no, better on these questions' if g['high'] < 0 else 'no, could be luck'} |"
                  for g in gaps]
        lines.append("")
    if runs != 1:
        judged = [v for v in (verdicts.get(r["item"]) for r in rows) if good(v) is not None]
        same = sum(1 for v in judged if v["same_every_run"]) / len(judged) if judged else None
        lines += ["## The judge against itself", "", f"Same faithful and correct verdict in all {runs} runs: "
                  f"{pct(same)} of {len(judged)} judged answers.", ""]
    lines += ["## Repeat check", ""]
    if runs != 1:
        lines.append(f"Not run with {runs} judgments per answer: every answer is already judged several times.")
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
    return "\n".join(lines)


def report(rows, verdicts, check, spend, out, folder, model=JUDGE, bar=REPEAT_BAR, stopped=None, runs=JUDGE_RUNS):
    (out / "REPORT.md").write_text(report_text(rows, verdicts, check, spend, out, folder, model, bar, stopped, runs),
                                   encoding="utf-8")


def score(rows, out, budget, audience, answers_label, model=JUDGE, runs=JUDGE_RUNS, repeat_share=REPEAT_SHARE,
          repeat_bar=REPEAT_BAR, prompts=None, chosen=None, resume=None):
    """Judge every answer of `rows` not yet judged in `out`, each verdict saved the moment it arrives; then the repeat check
    when there is one judgment per answer. No new answer is judged once `budget` dollars are spent by this call, or once the
    provider refused the account. Returns the verdicts, the repeat check, the refusal (if any), the dollars spent and the
    report's text; the caller writes REPORT.md."""
    done, repeats_done = saved(out / "verdicts.jsonl", runs), saved(out / "repeat_verdicts.jsonl")
    out.mkdir(parents=True, exist_ok=True)
    print("trace:", trace.start(out, "answer_scores"))
    spend, stopped = Spend(), []
    try:
        ask = make_ask(spend)
        verdicts = judge_all(ask, rows, audience, budget, spend, model=model, done=done,
                             save=saver(out / "verdicts.jsonl", rows), stopped=stopped, repeats=runs, prompts=prompts)
        check = {"n": 0, "faithful_match": None, "correct_match": None}
        if not stopped and runs == 1:
            check = repeat_check(ask, rows, verdicts, audience, repeat_share, model=model, budget=budget, spend=spend,
                                 done=repeats_done, save=saver(out / "repeat_verdicts.jsonl", rows), stopped=stopped,
                                 prompts=prompts)
    finally:
        trace.stop()
    (out / "repeat_check.json").write_text(json.dumps(check, indent=1), encoding="utf-8")
    text = report_text(rows, verdicts, check, folder_spend(out), out, answers_label, model, repeat_bar, stopped, runs, chosen,
                       resume)
    return {"verdicts": verdicts, "check": check, "stopped": stopped, "spent": spend.dollars(), "text": text}


def read_run(path):
    """The settings a folder was started with (run.json). One saved before the rename holds "mode" ("fast" / "full"); it is
    read as judge_runs 1 / 3, so an old folder resumes as it was started."""
    settings = json.loads(Path(path).read_text(encoding="utf-8"))
    if "mode" in settings:
        settings.setdefault("judge_runs", RUNS_OF_OLD_MODE[settings["mode"]])
        del settings["mode"]
    return settings


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", default=ANSWERS, help="an answers run folder (python -m evaluation.answers)")
    ap.add_argument("--corpus", default="fastapi")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--limit", type=int, default=0, help="the first n questions' answers only (a sample)")
    ap.add_argument("--repeat-share", type=float, default=REPEAT_SHARE)
    ap.add_argument("--judge-runs", type=int, default=JUDGE_RUNS,
                    help="judgments per answer: 1 (plus the repeat check) or 3 (the majority counts, no repeat check)")
    ap.add_argument("--budget", type=float, help="no new answer is judged once this run has spent this many dollars")
    ap.add_argument("--resume", help="an earlier answer_scores folder: its saved verdicts are kept, only the rest is judged")
    ap.add_argument("--estimate", action="store_true", help="print what would be judged and its cost, call nothing")
    a = ap.parse_args()
    if a.resume:                                           # the settings the folder was started with win over the defaults
        out = Path(a.resume) if Path(a.resume).is_absolute() else ROOT / a.resume
        if (out / "run.json").exists():
            vars(a).update(read_run(out / "run.json"))
    else:
        out = ROOT / "results" / f"{datetime.now():%Y-%m-%d_%H%M%S}_answer_scores"
    rows = load_answers(a.answers, a.corpus, a.split)
    if a.limit:
        keep = list(dict.fromkeys(r["id"] for r in rows))[: a.limit]
        rows = [r for r in rows if r["id"] in keep]
    if not valid_runs(a.judge_runs):
        ap.error(f"--judge-runs must be 1 or an odd number of 3 or more, not {a.judge_runs}")
    if not 0 < a.repeat_share <= 1:                        # as judge.repeat_share in the config
        ap.error(f"--repeat-share must be above 0 and at most 1 (0.10 = one answer in ten), not {a.repeat_share}")
    done, repeats_done = saved(out / "verdicts.jsonl", a.judge_runs), saved(out / "repeat_verdicts.jsonl")
    todo, repeats, dollars = estimate(rows, done, repeats_done, a.repeat_share, a.judge_runs)
    print(f"{len(done)} answers already judged; to judge: {todo} answers + about {repeats} repeat-check answers, "
          f"about ${dollars:.2f} at ${COST_PER_ANSWER} per judgment, {how_judged(a.judge_runs)}")
    if a.estimate:
        return
    if a.budget is None:
        sys.exit("--budget is needed for a paid run")
    out.mkdir(parents=True, exist_ok=True)
    if not a.resume:
        (out / "run.json").write_text(json.dumps({k: getattr(a, k) for k in ("answers", "corpus", "split", "limit",
                                                                           "repeat_share", "judge_runs")}, indent=1),
                                      encoding="utf-8")
    result = score(rows, out, a.budget, PROFILES[a.corpus]["audience"], a.answers, runs=a.judge_runs,
                   repeat_share=a.repeat_share)
    (out / "REPORT.md").write_text(result["text"], encoding="utf-8")
    print(f"saved: {out}  (REPORT.md); this run spent ${result['spent']:.2f}")
    if result["stopped"]:
        sys.exit(f"STOPPED: the provider refused the account: {result['stopped'][0][:300]}")


if __name__ == "__main__":
    main()
