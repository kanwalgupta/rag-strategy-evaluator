# Full mode (DECISIONS 2026-10-28, and 2026-11-09 "The true fast / full mode"): one command runs the retrieval scores, then
# writes an answer for every question x compared setup with the config's generator, then judges every answer with the
# config's judge, all into one results folder with one REPORT.md. Fast mode (the default) stops after the retrieval scores.
#   python -m evaluation.run --config my.toml --mode full
#   python -m evaluation.run --config my.toml --mode full --resume results/<folder>    finish a stopped run
# Before any paid step it prints the estimated cost and refuses to start unless spending.budget_usd covers it (0 = no paid
# step). The estimate uses measured costs: one gpt-4o-mini answer (answers.COST_PER_ANSWER) and one gemini-4-argon
# judgment (answer_scores.COST_PER_ANSWER), both at the 2,000-token text budget; a larger budget scales them up. Every answer
# and every verdict is saved; a provider refusing the account (no credit, a spend cap, a bad key) stops the run at once with
# its reason, and --resume pays only for what the folder is missing. The models read and write language only; every cost,
# share and gap is plain Python.
import asyncio
import json
from datetime import datetime
from pathlib import Path

from evaluation import answer_scores as scores
from evaluation import answers
from evaluation import run as search
from evaluation.judge import PRICES as JUDGE_PRICES
from evaluation.writer import trace

MARK = "<!-- full mode: the answer scores follow -->"     # REPORT.md is the search report, then this line, then the answers
RUN_FILE = "full_run.json"                            # the settings a full run started with; a resume keeps them
MEASURED_WRITER, MEASURED_JUDGE = answers.MODEL, scores.JUDGE   # the models the per-answer costs were measured with
JUDGE_KEYS = ("model", "faithful_prompt", "correct_prompt", "audience", "runs", "repeat_share", "repeat_bar")


def setups_of(plan):
    """The compared setups answers are written for: every chunking x search method of the run except random order."""
    return [(c, m) for c in plan["chunkings"] for m in plan["methods"] if m in answers.SEARCHES]


def model_problems(generator, judge):
    """A model with no known price can't be held to the budget, so full mode refuses it."""
    out = []
    if generator["model"] not in answers.PRICES:
        out.append(f"generator.model = \"{generator['model']}\" has no known price (evaluation/answers.py PRICES: "
                   f"{', '.join(answers.PRICES)}), so its spending can't be held to spending.budget_usd")
    if judge["model"] not in JUDGE_PRICES:
        out.append(f"judge.model = \"{judge['model']}\" has no known price (evaluation/judge.py PRICES: "
                   f"{', '.join(JUDGE_PRICES)}), so its spending can't be held to spending.budget_usd")
    return out


def estimate(n_answers, to_write, done, repeats_done, judge, budget_tokens):
    """What the paid steps would cost: the answers still to write and the judgments still to make (every answer is assumed
    written), each at its measured cost, scaled up when the text budget is larger than the 2,000 tokens it was measured at."""
    rows = [{"item": i, "answer": ""} for i in range(1, n_answers + 1)]
    to_judge, repeats, judging = scores.estimate(rows, done, repeats_done, judge["repeat_share"], judge["runs"])
    k = max(1.0, budget_tokens / search.BUDGET)
    writing = to_write * answers.COST_PER_ANSWER * k
    return {"answers": n_answers, "to_write": to_write, "to_judge": to_judge, "repeats": repeats,
            "writing": writing, "judging": judging * k, "total": writing + judging * k}


def estimate_lines(est, generator, judge, budget):
    caveat = lambda used, measured: "" if used == measured else f"; measured with {measured}, so for {used} a rough guide"
    return [f"Full mode estimate: {est['to_write']} of {est['answers']} answers to write, about ${est['writing']:.2f} "
            f"(${answers.COST_PER_ANSWER:.5f} per answer{caveat(generator['model'], MEASURED_WRITER)}); "
            f"{est['to_judge']} answers to judge x {judge['runs']} + about {est['repeats']} repeat-check answers, about "
            f"${est['judging']:.2f} (${scores.COST_PER_ANSWER} per judgment{caveat(judge['model'], MEASURED_JUDGE)}).",
            f"In all about ${est['total']:.2f}; spending.budget_usd = ${budget:.2f}."]


def refusal(est, budget):
    """Why the paid steps may not start, or None. Nothing to pay for always passes."""
    if est["total"] <= 0 or budget >= est["total"]:
        return None
    zero = " (0 means no paid step may run)" if budget == 0 else ""
    return (f"Full mode refused: the estimate, ${est['total']:.2f}, is more than spending.budget_usd = ${budget:.2f}{zero}. "
            f"Nothing was run or paid for. Set spending.budget_usd in the config to at least {est['total']:.2f} to run it, "
            "or use --mode fast for the retrieval scores only (free).")


def make_client():
    """The generator's client (OpenAI). Tests replace this function, so no test reaches the network."""
    from evaluation.env import load_env
    load_env()
    from openai import AsyncOpenAI
    return AsyncOpenAI()


def read_answers(out):
    path = out / "answers.jsonl"
    return [json.loads(line) for line in open(path, encoding="utf-8")] if path.exists() else []


def write_answers(out, plan, questions, chosen, generator, old, budget):
    """Every question x setup answered and saved to answers.jsonl, in a fixed order (the line number is the item the
    verdicts point to). On a resume only the answers that failed are asked again. No new call starts once `budget` dollars
    are spent. Returns (rows, spent, stopped)."""
    todo = [i for i, r in enumerate(old) if r.get("answer") is None] if old else None
    if old and not todo:
        return old, 0.0, []
    corpus = plan["corpora"][next(iter(plan["corpora"]))]
    work = answers.prepare(questions, None, chosen, docs=corpus["docs"], budget=plan["budget"], tokenizer=plan["tokenizer"])
    if old and [(r["id"], r["chunking"], r["method"]) for r in old] != [(q["id"], *s) for q, s, _, _ in work]:
        raise SystemExit(f"{out / 'answers.jsonl'} does not match this run's questions and setups; nothing was paid for. "
                         "Resume with the config the run was started with.")
    todo = list(range(len(work))) if todo is None else todo
    prompt = Path(generator["prompt"])
    stopped = []
    print(f"Writing {len(todo)} answers with {generator['model']}, prompt {prompt.name}")
    print("trace:", trace.start(out, "answers"))
    try:
        new = asyncio.run(answers.write_all(make_client(), prompt.read_text(encoding="utf-8"), [work[i] for i in todo],
                                            generator["model"], prompt.name, stopped, budget))
    finally:
        trace.stop()
    rows = list(old) if old else [None] * len(work)
    for i, r in zip(todo, new):
        rows[i] = r
    (out / "answers.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return rows, sum(r.get("cost") or 0 for r in new), stopped


def answers_section(rows, generator, plan, chosen, est):
    ok = [r for r in rows if r.get("answer") is not None]
    return ["# Full mode: answers and the judge", "",
            f"Every question of this run (answerable or not) x the {len(chosen)} compared setups = {len(rows)} answers, each "
            f"written by `{generator['model']}` (prompt `{Path(generator['prompt']).name}`) from the passages its setup hands "
            f"over within the {plan['budget']:,}-token budget. Written: {len(ok)}; failed: {len(rows) - len(ok)} (counted, never "
            f"judged). Answer cost: ${sum(r.get('cost') or 0 for r in ok):.2f}, from each answer's token counts. Estimated "
            f"before this run: ${est['total']:.2f} for what was left to do.", "",
            "The winning configuration above is picked on the search scores; the answer scores below are shown beside it, "
            "not used to pick (no tie rule for the answer score is agreed yet).", ""]


def write_report(out, lines):
    """REPORT.md: the search report as the search run wrote it, then the full mode's part (replaced on every resume)."""
    path = out / "REPORT.md"
    head = path.read_text(encoding="utf-8").split(MARK)[0].rstrip("\n") if path.exists() else ""
    path.write_text(f"{head}\n\n{MARK}\n\n" + "\n".join(lines).rstrip("\n") + "\n", encoding="utf-8")


def run_full(plan, resume=None):
    """Retrieval, answers, judge: one folder, one report. Returns the folder."""
    settings = plan["settings"]
    corpus = next(iter(plan["corpora"]))
    questions = plan["corpora"][corpus]["questions"]
    if resume:
        out = Path(resume).resolve()
        if not (out / RUN_FILE).exists():
            raise SystemExit(f"{out} is not a full-mode results folder (no {RUN_FILE}): nothing to resume.")
        started = json.loads((out / RUN_FILE).read_text(encoding="utf-8"))
        generator, judge, chosen = started["generator"], started["judge"], [tuple(s) for s in started["setups"]]
        if started["questions"] != [q["id"] for q in questions]:
            raise SystemExit(f"The questions differ from the ones {out} was started with; nothing was paid for. Resume with "
                             "the config and questions file the run was started with.")
    else:
        out, started = None, None
        generator, chosen = dict(settings["generator"]), setups_of(plan)
        judge = {k: settings["judge"][k] for k in JUDGE_KEYS}
    bad = model_problems(generator, judge)
    if bad:
        raise SystemExit("Full mode problem: " + "; ".join(bad) + ".")
    old = read_answers(out) if out else []
    n = len(questions) * len(chosen)
    to_write = sum(1 for r in old if r.get("answer") is None) if old else n
    done = scores.saved(out / "verdicts.jsonl", judge["runs"]) if out else {}
    repeats_done = scores.saved(out / "repeat_verdicts.jsonl") if out else {}
    est = estimate(n, to_write, done, repeats_done, judge, plan["budget"])
    budget = settings["spending"]["budget_usd"]
    print("\n".join(estimate_lines(est, generator, judge, budget)))
    why = refusal(est, budget)
    if why:
        raise SystemExit(why)

    if out is None:                                                    # retrieval scores and the winner: free, local
        out = search.run(plan)
        started = {"config": str(plan["config"]), "generator": generator, "judge": judge, "setups": chosen,
                   "questions": [q["id"] for q in questions], "runs": []}
        (out / RUN_FILE).write_text(json.dumps(started, indent=1), encoding="utf-8")   # before any paid step: a crash resumes
    hint = (f"`python -m evaluation.run --config {plan['config']} --mode full --resume {search.shown(out)}` "
            "(it pays only for what this folder is missing)")
    rows, spent_writing, stopped = write_answers(out, plan, questions, chosen, generator, old, budget)
    lines = answers_section(rows, generator, plan, chosen, est)
    result = None
    if stopped:
        lines += ["## Stopped early", "", f"The generator's provider refused the account: `{stopped[0][:300]}`", "",
                  f"Every answer written is saved in answers.jsonl; nothing was judged. After fixing the account: {hint}.", ""]
    else:
        keys = {q["id"]: q for q in questions}
        judged = [{**r, "item": i, "expected_answer": keys[r["id"]]["expected_answer"]} for i, r in enumerate(rows, 1)]
        result = scores.score(judged, out, budget - spent_writing, judge["audience"],
                              f"{out.parent.name}/{out.name}", model=judge["model"], runs=judge["runs"],
                              repeat_share=judge["repeat_share"], repeat_bar=judge["repeat_bar"],
                              prompts=(judge["faithful_prompt"], judge["correct_prompt"]), chosen=chosen, resume=hint)
        lines.append(result["text"])
        stopped = result["stopped"]
    write_report(out, lines)
    spent_judging = result["spent"] if result else 0.0
    started["runs"].append({"at": datetime.now().strftime("%Y-%m-%d %H:%M"), "estimate_usd": round(est["total"], 4),
                            "budget_usd": budget, "answers_usd": round(spent_writing, 4),
                            "judge_usd": round(spent_judging, 4), "stopped": stopped[0][:300] if stopped else None})
    (out / RUN_FILE).write_text(json.dumps(started, indent=1), encoding="utf-8")
    print(f"\nSaved: {search.shown(out)}  (REPORT.md: the search scores, then the answer scores; answers.jsonl, verdicts.jsonl)"
          f"; this run spent ${spent_writing + spent_judging:.2f} (answers ${spent_writing:.2f}, judge ${spent_judging:.2f})")
    if stopped:
        raise SystemExit(f"STOPPED: the provider refused the account: {stopped[0][:300]}. To finish: {hint}")
    return out
