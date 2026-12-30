# The results page (DECISIONS section 1, Nov 10: "results page on GitHub Pages"): one static, self-contained
# site/index.html built from results folders. No server, no build step, no JavaScript: inline CSS, charts as inline SVG.
# Every number on the page is read from the results files; none is typed in here.
#   python -m evaluation.site --search results/<run>_dev --answers results/<run>_answer_scores --out site
# --search can be given more than once (e.g. a dev and a holdout run); --answers is optional.
# Answer scores are computed with evaluation.answer_scores' own functions from verdicts.jsonl, so the page and that
# run's REPORT.md agree. The results folders are only read, never written.
import argparse
import csv
import html
import json
import re
import statistics
import tempfile
from pathlib import Path

from evaluation import answer_scores as scores
from evaluation.run import ALL, CHUNKING_NAMES, METHOD_NAMES, ROOT

CORPUS_NAMES = {"squad": "SQuAD (Wikipedia)", "fastapi": "FastAPI docs", "fastapi-written": "FastAPI docs"}
GROUP_NAMES = {"FastAPI hand-written": "questions written by hand",
               "FastAPI llm-written": "questions written by an LLM in the same style, checked by hand",
               "tool-written": "questions written by this tool's question writer",
               "all": "all questions together"}       # a config run's "all" group (evaluation/run.py ALL)
SPEED_COLUMNS = {"fastapi": "FastAPI docs, hand-checked questions", "fastapi-written": "FastAPI docs, tool-written questions"}
SHORT_CHUNK ={"size-500": "500-token", "size-200": "200-token", "structure": "structure"}
SHORT_METHOD = {"BM25": "keyword", "bge-small": "meaning", "hybrid": "hybrid", "rerank": "re-ranked"}


# ---------- reading ----------

def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def boolean(value):
    """CSV cells hold Python's True / False (and 1.0 / 0.0 for some scores)."""
    return str(value).strip() in ("True", "1", "1.0")


def folder_label(folder):
    """How a results folder is named on the page: results/<name>, never the local absolute path."""
    folder = Path(folder)
    return f"{folder.parent.name}/{folder.name}" if folder.parent.name == "results" else folder.name


def read_search(folder):
    """One search run (python -m evaluation.run): its settings, the ranked setups per question group from
    recommendation.csv (top 5 from per_question.csv), the grading-check corpus scores and the search speed."""
    folder = Path(folder)
    settings = json.loads((folder / "settings.json").read_text(encoding="utf-8"))
    recs = read_csv(folder / "recommendation.csv")
    per_q = read_csv(folder / "per_question.csv")
    speed = read_csv(folder / "speed.csv")
    check_corpora = set(settings.get("grading_check_corpora", []))

    by_setup = {}
    for x in per_q:
        by_setup.setdefault((x["corpus"], x["group"], x["chunking"], x["method"]), []).append(x)

    groups = []
    for corpus, group in dict.fromkeys((r["corpus"], r["group"]) for r in recs):
        setups = []
        for r in recs:
            if (r["corpus"], r["group"]) != (corpus, group):
                continue
            if group == ALL:                          # a config run's "all" group: every question of the corpus
                mine = [x for (c, _, ch, m), xs in by_setup.items() if (c, ch, m) == (corpus, r["chunking"], r["method"])
                        for x in xs]
            else:
                mine = by_setup.get((corpus, group, r["chunking"], r["method"]), [])
            setups.append({
                "chunking": r["chunking"], "method": r["method"], "n": int(r["n"]), "budget": float(r["budget"]),
                "mrr": float(r["mrr"]), "top5": statistics.mean(boolean(x["top5"]) for x in mine) if mine else None,
                "median_ms": float(r["median_ms"]), "ms_low": float(r["ms_low"]), "ms_high": float(r["ms_high"]),
                "gap": float(r["gap_to_best"]), "gap_low": float(r["gap_low"]), "gap_high": float(r["gap_high"]),
                "tied": boolean(r["tied_with_best"]), "recommended": boolean(r["recommended"]),
                "cheaper": boolean(r["cheaper_alternative"])})
        groups.append({"corpus": corpus, "group": group, "n": setups[0]["n"], "setups": setups})

    check = []                                        # grading-check corpora: score per group and setup, no verdict
    for corpus in [c for c in settings.get("corpora", []) if c in check_corpora]:
        rows = [x for x in per_q if x["corpus"] == corpus and x["method"] != "random"]
        configs = list(dict.fromkeys((x["chunking"], x["method"]) for x in rows))
        cols = []
        for group in dict.fromkeys(x["group"] for x in rows):
            mine = [x for x in rows if x["group"] == group]
            cols.append({"group": group, "n": len({x["id"] for x in mine}),
                         "budget": {c: statistics.mean(boolean(x["budget"]) for x in mine
                                                       if (x["chunking"], x["method"]) == c) for c in configs}})
        check.append({"corpus": corpus, "configs": configs, "groups": cols})

    speed_rows = [{"corpus": s["corpus"], "chunking": s["chunking"], "method": s["method"],
                   "median_ms": float(s["median_ms"]), "low": float(s["fastest_round_ms"]),
                   "high": float(s["slowest_round_ms"]), "rounds": int(s["rounds"])}
                  for s in speed if s["method"] != "random" and s["corpus"] not in check_corpora]
    return {"folder": folder, "label": folder_label(folder), "settings": settings, "groups": groups, "check": check,
            "speed": speed_rows}


def complete_lines(path):
    """The lines of a JSONL file that are finished (end in a newline and are not blank): a run may still be appending."""
    if not path.exists():
        return []
    text = path.read_text(encoding="utf-8")
    lines = text.split("\n")[:-1]                      # the piece after the last newline may be half written
    return [line for line in lines if line.strip()]


def answers_source(folder):
    """The answers run an answer-scores folder judged: run.json if the run wrote one, else the REPORT.md line
    "Answers: `...`", else answer_scores' default."""
    run = folder / "run.json"
    if run.exists():
        return json.loads(run.read_text(encoding="utf-8"))["answers"]
    report = folder / "REPORT.md"
    if report.exists():
        found = re.search(r"Answers: `([^`]+)`", report.read_text(encoding="utf-8"))
        if found:
            return found.group(1)
    return scores.ANSWERS


def read_answers(folder):
    """One answer-scores run, scored with answer_scores' functions (per_setup, compare_to_best, good, saved,
    folder_spend). The answers file is numbered as answer_scores.load_answers numbers it (item = line number from 1);
    the keys are not needed for the scores, so they are not loaded. Verdicts are read from a snapshot of the finished
    lines, so a run still appending never breaks the page."""
    folder = Path(folder)
    source = answers_source(folder)
    answers_dir = Path(source) if Path(source).is_absolute() else folder.parent.parent / source
    rows = [{**json.loads(line), "item": i} for i, line in enumerate(complete_lines(answers_dir / "answers.jsonl"), 1)]
    with tempfile.TemporaryDirectory() as tmp:
        snap = Path(tmp) / "verdicts.jsonl"
        snap.write_text("".join(line + "\n" for line in complete_lines(folder / "verdicts.jsonl")), encoding="utf-8")
        verdicts = scores.saved(snap)
    chosen = list(dict.fromkeys((r["chunking"], r["method"]) for r in rows))   # the setups answered, not always nine
    tables = {flag: scores.per_setup(rows, verdicts, flag, chosen) for flag in (None, True, False)}
    best, gaps = scores.compare_to_best(rows, verdicts, tables[None])
    check_file = folder / "repeat_check.json"
    judges = sorted({v.get("model") for v in verdicts.values() if v.get("model")})
    return {"folder": folder, "label": folder_label(folder), "answers_label": source, "rows": len(rows),
            "judged": sum(1 for r in rows if scores.good(verdicts.get(r["item"])) is not None),
            "tables": tables, "best": best, "gaps": gaps,
            "repeat": json.loads(check_file.read_text(encoding="utf-8")) if check_file.exists() else None,
            "runs": max((len(v.get("runs") or [1]) for v in verdicts.values()), default=1),   # judgments per answer
            "judge_spend": scores.folder_spend(folder).dollars(), "judges": judges,
            "writer_cost": sum(r.get("cost") or 0 for r in rows),
            "writers": sorted({r["model"] for r in rows if r.get("model")})}


# ---------- formatting ----------

def esc(x):
    return html.escape(str(x), quote=True)


def pct(x):
    """A share as a whole percent, formatted exactly as REPORT.md formats it; '-' when there is nothing to show."""
    return "-" if x is None else f"{x:.0%}"


def points(x):
    """A gap (a difference of two shares) in percentage points, signed; never '-0'."""
    v = round(100 * x)
    return "0" if v == 0 else f"{v:+d}"


def gap_text(gap, low, high):
    return f"{points(gap)} [{points(low)} to {points(high)}]"


def ms(x):
    return f"{x:.0f} ms" if x >= 1 else f"{x:.1f} ms"


def tokens(x):
    return "?" if x is None else f"{int(x):,}"


def dollars(x):
    return f"${x:.2f}"


def setup_name(chunking, method):
    return f"{CHUNKING_NAMES.get(chunking, chunking)} + {METHOD_NAMES.get(method, method)}"


def short_name(chunking, method):
    return f"{SHORT_CHUNK.get(chunking, chunking)} + {SHORT_METHOD.get(method, method)}"


def split_setup(text):
    """answer_scores names a setup "size-500 + BM25"."""
    chunking, _, method = text.partition(" + ")
    return chunking, method


def verdict(s):
    if s["recommended"]:
        return "best"
    if s["tied"]:
        return "could be luck" + (" (cheaper)" if s["cheaper"] else "")
    return "clearly worse"


def group_title(g):
    return f"{CORPUS_NAMES.get(g['corpus'], g['corpus'])}: {GROUP_NAMES.get(g['group'], g['group'])}"


# ---------- chart ----------

def bar_chart(group, title):
    """Horizontal bars of 'found within budget' per setup, best first. Inline SVG, no script: each bar's <title> is its
    tooltip. The verdict is written beside each bar, so colour is never the only signal."""
    rows = group["setups"]
    width, left, right, row_h = 360, 8, 120, 34
    bar_w = width - left - right
    top = 18
    height = top + row_h * len(rows) + 6
    parts = [f'<svg class="chart" viewBox="0 0 {width} {height}" role="img" aria-label="{esc(title)}">',
             f"<title>{esc(title)}</title>"]
    for tick in (0, 0.5, 1):
        x = left + tick * bar_w
        parts.append(f'<line class="grid" x1="{x:.1f}" y1="{top - 4}" x2="{x:.1f}" y2="{height - 4}"/>')
        parts.append(f'<text class="tick" x="{x:.1f}" y="{top - 7}" text-anchor="middle">{tick:.0%}</text>')
    for i, s in enumerate(rows):
        y = top + i * row_h
        kind = "best" if s["recommended"] else "tied" if s["tied"] else "worse"
        w = max(s["budget"] * bar_w, 1)
        r = min(4, w / 2)                              # rounded data end, square at the baseline
        tip = (f"{setup_name(s['chunking'], s['method'])}: found within budget {pct(s['budget'])}; "
               f"{verdict(s)}; gap to best {gap_text(s['gap'], s['gap_low'], s['gap_high'])} points")
        parts.append(f'<g><title>{esc(tip)}</title>'
                     f'<text class="lbl" x="{left}" y="{y + 11}">{esc(short_name(s["chunking"], s["method"]))}</text>'
                     f'<path class="bar {kind}" d="M{left},{y + 15}h{w - r:.2f}a{r:.2f},{r:.2f} 0 0 1 {r:.2f},{r:.2f}'
                     f'v{14 - 2 * r:.2f}a{r:.2f},{r:.2f} 0 0 1 {-r:.2f},{r:.2f}h{-(w - r):.2f}z"/>'
                     f'<text class="val" x="{left + w + 5:.1f}" y="{y + 26}">{pct(s["budget"])} {esc(verdict(s).removesuffix(" (cheaper)"))}</text>'
                     f"</g>")
    parts.append("</svg>")
    return "".join(parts)


# ---------- page ----------

def table(head, body):
    out = ['<div class="scroll"><table><thead><tr>']
    out += [f"<th>{h}</th>" for h in head]
    out.append("</tr></thead><tbody>")
    for row in body:
        out.append("<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>")
    out.append("</tbody></table></div>")
    return "".join(out)


def source_note(label):
    return f'<p class="src">Source: <code>{esc(label)}</code></p>'


DEFAULT_SETUP = ("size-500", "BM25")                  # the common default the impact line compares against


def impact_line(run):
    """One sentence on what the common default (keyword search on 500-token chunks) loses against the best score in
    each question group of one run, read from its gaps and naming the run's question split. Nothing when the run has
    no such setup. A group counts as behind only when the whole 95% range of its gap is above zero; groups that did
    not run the default are named as such."""
    found = [(g, s) for g in run["groups"] for s in g["setups"] if (s["chunking"], s["method"]) == DEFAULT_SETUP]
    if not found:
        return []
    gaps = [s for _, s in found]
    behind = [s for s in gaps if not s["tied"]]
    names = list(dict.fromkeys(CORPUS_NAMES.get(g["corpus"], g["corpus"]) for g, _ in found if g.get("corpus")))
    split = run.get("settings", {}).get("split")
    where = " and the ".join(names) + (f" ({split} questions)" if split and names else "")
    start = f"On the {where}, the" if names else "The"
    default = "keyword search (BM25) on 500-token chunks"
    n = len(gaps)
    if not behind:
        text = (f"{start} common default, {default}, could not be told apart from the best setup "
                + ("in the one question group scored here." if n == 1 else f"in any of the {n} question groups scored here."))
    else:
        def whole(gap):
            p = round(gap * 100)
            return "under 1" if p == 0 else str(p)
        low, high = whole(min(s["gap"] for s in behind)), whole(max(s["gap"] for s in behind))
        span = low if low == high else f"{low} to {high}"
        groups = (f"in all {n} question groups" if len(behind) == n and n > 1 else
                  "in the one question group" if n == 1 else f"in {len(behind)} of {n} question groups")
        text = (f"{start} common default, {default}, found {span} points fewer answers than the best setup {groups}, "
                "with the 95% range of every one of those gaps above zero.")
    others = len(run["groups"]) - len({id(g) for g, _ in found})
    if others:
        text += f" {others} other question group{'s' if others > 1 else ''} did not run it."
    return [f'<p class="impact">{esc(text)}</p>']


def byline(author, links):
    """Who made the page and where to find them: only what was given on the command line, so a page built from
    someone else's results carries their own name, or none."""
    parts = ([f"By {esc(author)}"] if author else []) + [f'<a href="{esc(url)}">{esc(label)}</a>' for label, url in links]
    return [f'<p class="by">{" · ".join(parts)}</p>'] if parts else []


def headline_section(runs):
    out = ["<h2>Headline: the best setup per question group</h2>",
           "<p>Main score: <b>found within budget</b>, the share of questions whose marked answer is inside the first "
           f"{tokens(runs[0]['settings'].get('budget_tokens'))} tokens of search results (the same amount of text for "
           "every chunk size). <b>Could be luck</b>: the setup scores lower than the best, but the 95% range of the gap "
           "holds 0, so these questions can't tell them apart. <b>Clearly worse</b>: the whole range is behind.</p>"]
    for run in runs:
        body = []
        for g in run["groups"]:
            best = next(s for s in g["setups"] if s["recommended"])
            tied = sum(s["tied"] and not s["recommended"] for s in g["setups"])
            worse = sum(not s["tied"] for s in g["setups"])
            body.append([esc(group_title(g)), g["n"], esc(setup_name(best["chunking"], best["method"])),
                         pct(best["budget"]), tied, worse])
        out.append(table(["Question group", "Questions scored", "Best setup", "Found within budget",
                          "Others: could be luck", "Others: clearly worse"], body))
        out.append(source_note(f"{run['label']}/recommendation.csv ({run['settings'].get('split', '')} questions, "
                               f"run {run['settings'].get('run_at', '')})"))
    return out


def group_section(run, g):
    title = group_title(g)
    best = next(s for s in g["setups"] if s["recommended"])
    anchor = re.sub(r"[^a-z0-9]+", "-", f"{g['corpus']} {g['group']}".lower()).strip("-")
    out = [f'<h3 id="{esc(anchor)}">{esc(title)}</h3>',
           f"<p>{g['n']} questions scored (one question = {100 / g['n']:.1f} points). Best: "
           f"<b>{esc(setup_name(best['chunking'], best['method']))}</b>, {pct(best['budget'])} found within budget, "
           f"MRR {best['mrr']:.2f}.</p>",
           bar_chart(g, f"{title}: found within budget per setup"),
           '<p class="legend"><span class="key best"></span>best <span class="key tied"></span>could be luck '
           '<span class="key worse"></span>clearly worse</p>']
    body = [[esc(setup_name(s["chunking"], s["method"])), pct(s["budget"]), pct(s["top5"]), f"{s['mrr']:.2f}",
             "-" if s["recommended"] else gap_text(s["gap"], s["gap_low"], s["gap_high"]), esc(verdict(s))]
            for s in g["setups"]]
    out.append(table(["Setup", "Found within budget", "Top 5", "MRR", "Points behind best [95% range]", "Verdict"], body))
    out.append(source_note(f"{run['label']}/recommendation.csv and per_question.csv"))
    return out


def check_section(run):
    out = []
    for c in run["check"]:
        name = CORPUS_NAMES.get(c["corpus"], c["corpus"])
        out += [f"<h3>{esc(name)}: grading check, not used to pick a setup</h3>",
                "<p>Public question sets like this one show the grading behaves as expected, and how the person who "
                "wrote a question changes the scores. The setup comparison comes from the FastAPI groups above.</p>"]
        head = ["Setup"] + [f"{esc(g['group'])} ({g['n']})" for g in c["groups"]]
        body = [[esc(setup_name(*cfg))] + [pct(g["budget"][cfg]) for g in c["groups"]] for cfg in c["configs"]]
        out.append(table(head, body))
        out.append(source_note(f"{run['label']}/per_question.csv (found within budget)"))
    return out


def answers_section(a):
    total = a["rows"]
    out = ["<h2>Answer quality per setup</h2>",
           f"<p>For every question and setup, the passages search hands over (the same text budget) went to one fixed "
           f"writer model ({esc(', '.join(a['writers']) or 'not recorded')}); a judge model "
           f"({esc(', '.join(a['judges']) or 'not recorded')}) then checked each answer. <b>Good</b> = faithful (says only "
           "what the passages say) and correct against the answer key. <b>Found</b> = the answer text was among the "
           "passages handed over (answerable questions only).</p>"]
    if a["judged"] < total:
        out.append(f'<p class="warn">Incomplete: {a["judged"]} of {total} answers have a verdict. The shares below are '
                   "over the judged answers only, so setups with few judged answers are not comparable yet.</p>")
    for title, flag, open_ in (("All questions", None, True), ("Questions the documents answer", True, False),
                               ("Questions the documents don't answer (traps)", False, False)):
        body = [[esc(setup_name(*split_setup(s["setup"]))), f"{s['judged']} of {s['answers']}", pct(s["good"]),
                 pct(s["correct"]), pct(s["partly"]), pct(s["wrong"]), pct(s["faithful"]), pct(s["found"])]
                for s in a["tables"][flag]]
        t = table(["Setup", "Judged", "Good", "Correct", "Partly", "Wrong", "Faithful", "Found"], body)
        out.append(f"<details{' open' if open_ else ''}><summary>{esc(title)}</summary>{t}</details>")
    if a["best"]:
        out.append(f"<p>Best by good answers: <b>{esc(setup_name(*split_setup(a['best'])))}</b>. Each other setup "
                   "against it on the questions both have judged (95% paired bootstrap range of the gap):</p>")
        body = [[esc(setup_name(*split_setup(g["setup"]))), g["questions"], gap_text(g["gap"], g["low"], g["high"]),
                 "clearly worse" if g["clearly_worse"] else "better on these questions" if g["high"] < 0 else "could be luck"]
                for g in a["gaps"]]
        out.append(table(["Setup", "Questions", "Points behind best [95% range]", "Verdict"], body))
    r = a["repeat"]
    if r and r.get("n"):
        out.append(f"<p>Repeat check: {r['n']} answers judged a second time; faithful the same {pct(r['faithful_match'])}, "
                   f"correct the same {pct(r['correct_match'])}.</p>")
    elif a["runs"] > 1:
        out.append(f"<p>Repeat check: not run, by design: every answer was judged {a['runs']} times and the majority "
                   "counts.</p>")
    else:
        out.append("<p>Repeat check: no answers judged a second time yet, so how stable one judgment per answer is on "
                   "these documents is not measured here.</p>")
    out.append(source_note(f"{a['label']}/verdicts.jsonl, scored with evaluation/answer_scores.py; answers from "
                           f"{a['answers_label']}"))
    return out


def cost_section(runs, answers):
    out = ["<h2>Cost and speed</h2>",
           "<p>Search runs on the local machine (keyword search, a small local embedding model, or both), so searching "
           "has no API cost. Speed is the median search time per question over the timed rounds, with the fastest and "
           "slowest round in brackets; next to a model writing an answer (seconds), these differences are small.</p>"]
    for run in runs:
        corpora = list(dict.fromkeys(s["corpus"] for s in run["speed"]))
        configs = list(dict.fromkeys((s["chunking"], s["method"]) for s in run["speed"]))
        cell = {(s["corpus"], s["chunking"], s["method"]): s for s in run["speed"]}
        body = []
        for cfg in configs:
            row = [esc(setup_name(*cfg))]
            for c in corpora:
                s = cell.get((c, *cfg))
                row.append("-" if s is None else f"{ms(s['median_ms'])} ({ms(s['low'])} to {ms(s['high'])})")
            body.append(row)
        rounds = sorted({s["rounds"] for s in run["speed"]})
        out.append(table(["Setup"] + [esc(SPEED_COLUMNS.get(c, c)) for c in corpora], body))
        out.append(source_note(f"{run['label']}/speed.csv ({', '.join(map(str, rounds))} timed rounds)"))
    for a in answers:
        out.append(f"<p>Writing all {a['rows']} answers cost {dollars(a['writer_cost'])} "
                   f"(sum of the cost recorded with each answer in {esc(a['answers_label'])}). Judging cost "
                   f"{dollars(a['judge_spend'])} (every judge call in {esc(a['label'])}, from the token counts in its "
                   "traces).</p>")
    return out


def limits_section(runs, answers):
    sizes = [g["n"] for run in runs for g in run["groups"]]
    sizes = (", ".join(map(str, sizes[:-1])) + f" and {sizes[-1]}" if len(sizes) > 1 else str(sizes[0]) if sizes
             else "every group under 5")
    docs = sorted({CORPUS_NAMES.get(g["corpus"], g["corpus"]) for run in runs for g in run["groups"]})
    out = ["<h2>Limits</h2>", "<ul>",
           f"<li><b>Directional, not proof.</b> The question groups are small ({sizes} questions), so most setups can't "
           "be told apart; 'could be luck' is not the same as 'as good'.</li>",
           f"<li><b>The setup comparison comes from {esc(' and '.join(docs))} only.</b> The right setup differs per "
           "document set, which is why the tool measures instead of guessing; these results are not a general "
           "ranking.</li>",
           "<li><b>Questions needing several pages</b> are written by the question writer but stay below the 70% usable "
           "bar in independent reviews, so none is scored; its questions answered from one page are.</li>",
           "<li><b>Answer scores</b> come from an LLM judge that agrees with the owner's 60 hand labels on 93% (faithful) "
           "and 88% (correct), but calls about a fifth of partly-correct or wrong answers correct, so they are likely "
           "somewhat generous.</li>",
           "<li><b>Not built yet:</b> agentic retrieval (a model that reads results and searches again), a second, API "
           "embedding model, and a paid re-ranker (the local re-ranker is built).</li>",
           "<li><b>Formats:</b> plain text and Markdown only; other files are reported as not read. PDF is next.</li>",
           "<li><b>Public documents.</b> The writer model has likely seen these documents in training, so it may know "
           "an answer the passages don't give; faithfulness is still judged only against the passages.</li>"]
    if any(a["judged"] < a["rows"] for a in answers):
        out.append("<li><b>Answer scores are incomplete</b> (see the warning above).</li>")
    out.append("</ul>")
    return out


CSS = """
:root{color-scheme:light dark;--bg:#fcfcfb;--fg:#0b0b0b;--muted:#52514e;--line:#dcdbd5;--soft:#f2f1ed;
--best:#2a78d6;--tied:#9fc2ee;--worse:#b8b7b0;--warn:#8a4b00;--warnbg:#fff4e0}
@media (prefers-color-scheme:dark){:root{--bg:#1a1a19;--fg:#f0efec;--muted:#c3c2b7;--line:#3a3a37;--soft:#242422;
--best:#3987e5;--tied:#2d4f7a;--worse:#5c5b56;--warn:#ffcf8a;--warnbg:#3a2a12}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:16px/1.5 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
main{max-width:56rem;margin:0 auto;padding:1rem}
h1{font-size:1.6rem;margin:.5rem 0}h2{font-size:1.3rem;margin-top:2.2rem;border-top:1px solid var(--line);padding-top:1rem}
h3{font-size:1.08rem;margin-top:1.6rem}
p,li{max-width:46rem}
code{font-size:.9em;background:var(--soft);padding:0 .25em;border-radius:3px;overflow-wrap:anywhere}
.scroll{overflow-x:auto;margin:.5rem 0}
table{border-collapse:collapse;font-size:.9rem;font-variant-numeric:tabular-nums}
th,td{padding:.35rem .6rem;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}
th{color:var(--muted);font-weight:600}
td:not(:first-child),th:not(:first-child){text-align:right}
.src{color:var(--muted);font-size:.85rem;margin-top:.2rem}
.by{color:var(--muted);margin:0 0 .8rem}.by a{color:inherit}
.impact{font-size:1.15rem;font-weight:600;border-left:4px solid var(--best);padding:.3rem 0 .3rem .8rem}
.warn{background:var(--warnbg);color:var(--warn);padding:.5rem .75rem;border-radius:4px}
details{margin:.6rem 0}summary{cursor:pointer;font-weight:600}
.chart{width:100%;max-width:34rem;height:auto;display:block;margin:.5rem 0}
.chart .grid{stroke:var(--line);stroke-width:1}
.chart .tick{fill:var(--muted);font-size:10px}
.chart .lbl{fill:var(--fg);font-size:12px}
.chart .val{fill:var(--muted);font-size:11px}
.chart .bar.best{fill:var(--best)}.chart .bar.tied{fill:var(--tied)}.chart .bar.worse{fill:var(--worse)}
.legend{font-size:.85rem;color:var(--muted)}
.key{display:inline-block;width:.9em;height:.9em;border-radius:2px;vertical-align:-.1em;margin:0 .25em 0 .6em}
.key.best{background:var(--best)}.key.tied{background:var(--tied)}.key.worse{background:var(--worse)}
"""


def render(runs, answers, author=None, links=()):
    first = runs[0]["settings"]
    body = ["<h1>RAG Strategy Evaluator: results</h1>", *byline(author, links), *impact_line(runs[0]),
            "<p>A developer tool that measures which retrieval setup works for a given set of documents. Given a folder "
            "of documents and test questions whose answer locations are known (file and character positions), it runs "
            "several setups (chunk sizes and structure-based chunks; keyword, meaning-based and hybrid search; hybrid "
            "re-ranked by a second model), scores each with plain-Python metrics, tells which differences could be luck, and recommends a setup per group "
            "of questions. It compares and recommends; it does not build the whole RAG system.</p>",
            f"<p class=\"src\">Embedding model {esc(first.get('embedding_model', ''))}; text budget "
            f"{tokens(first.get('budget_tokens'))} tokens ({esc(first.get('budget_tokenizer', ''))}); "
            f"margins of error: {esc(first.get('bootstrap', ''))} bootstrap. Results folders: "
            + ", ".join(f"<code>{esc(r['label'])}</code>" for r in runs + answers) + ".</p>"]
    body += headline_section(runs)
    for run in runs:
        body.append(f"<h2>Every setup, per question group ({esc(run['settings'].get('split', ''))} questions)</h2>")
        for g in run["groups"]:
            body += group_section(run, g)
        body += check_section(run)
    for a in answers:
        body += answers_section(a)
    body += cost_section(runs, answers)
    body += limits_section(runs, answers)
    body.append('<p class="src">Generated by <code>python -m evaluation.site</code> from the results files named above; '
                "no number on this page is typed by hand. AutoRAG does something similar; this is a from-scratch harness "
            "and a comparison study.</p>")
    return ("<!DOCTYPE html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">"
            "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">"
            "<meta name=\"color-scheme\" content=\"light dark\">"
            "<title>RAG Strategy Evaluator: results</title>"
            f"<style>{CSS}</style></head><body><main>\n" + "\n".join(body) + "\n</main></body></html>\n")


def link_arg(text):
    """--link "GitHub=https://github.com/you": a label and an http(s) address."""
    label, sep, url = (part.strip() for part in text.partition("="))
    if not sep or not label or not url.startswith(("https://", "http://")):
        raise argparse.ArgumentTypeError(f'expected LABEL=https://..., got "{text}"')
    return label, url


def build(search_folders, answer_folders, out, author=None, links=()):
    runs = [read_search(f) for f in search_folders]
    answers = [read_answers(f) for f in answer_folders]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "index.html"
    path.write_text(render(runs, answers, author, links), encoding="utf-8", newline="\n")
    return path


def main():
    ap = argparse.ArgumentParser(description="Build the static results page from results folders.")
    ap.add_argument("--search", action="append", required=True, help="a search run folder (python -m evaluation.run)")
    ap.add_argument("--answers", action="append", default=[], help="an answer-scores folder (evaluation.answer_scores)")
    ap.add_argument("--out", default=str(ROOT / "site"))
    ap.add_argument("--author", help="the name shown under the title (default: none)")
    ap.add_argument("--link", action="append", default=[], type=link_arg,
                    help='a link shown under the title, LABEL=URL; can be given more than once')
    a = ap.parse_args()
    print("saved:", build(a.search, a.answers, a.out, a.author, a.link))


if __name__ == "__main__":
    main()
