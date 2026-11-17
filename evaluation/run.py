# One command runs every strategy on every corpus and prints the results tables (DECISIONS 2026-10-24, week-3 plan):
#   python -m evaluation.run                        dev questions, all corpora, all chunkings (the default)
#   python -m evaluation.run --corpus squad --chunking size-500     a quicker partial run
#   python -m evaluation.run --split holdout        holdout: once, at the end of a week that tuned settings on dev
#   python -m evaluation.run --config my.toml       your own documents folder and questions file (config.example.toml);
#                                                   also writes winning_config.toml, the recommended setup in the same format
#   python -m evaluation.run --config my.toml --mode full      the same, then answers from every compared setup and the
#                                                   judge (paid; evaluation/full.py), all in one results folder
# --mode fast (the default) is the retrieval scores only: local and free (DECISIONS 2026-10-28, 2026-11-09).
# For each corpus that has answerable questions and each chunking (500 tokens, 200 tokens, structure), it runs random /
# BM25 / bge-small / hybrid / rerank (hybrid's top 20 reordered by a local re-ranker model), grades every ranked list,
# and prints tables split by group, by where the answer sits, by question kind and by tag, with each method compared to
# BM25 question by question, and search speed. Results go to results/.
# Pooled keys (DECISIONS 2026-11-09, "Pooling wired into the pipeline"): when a questions file F has a pooled key next to it
# (F's name + "_pooled.jsonl", written by python -m evaluation.pool) that matches F question for question, the run grades
# with it and REPORT.md says so; one that does not match is not used, and the console and REPORT.md say why.
#   python -m evaluation.run --no-pooled            grade with the keys written in advance (config: report.use_pooled = false)
import argparse
import csv
import json
import math
import random
import statistics
import time
from datetime import datetime
from pathlib import Path

from evaluation import confirmation
from evaluation import config as cfg
from evaluation.check_questions import check_rows, duplicate_ids, line_ending_problems
from evaluation.chunker import MODEL, MODEL_REVISION, chunk_corpus, load_tokenizer
from evaluation.grader import (answer_location, found_at_k, found_within_budget, is_fully_covered, is_touched,
                               reciprocal_rank, share_at_k)
from evaluation.parse import READABLE, parse, unreadable
from evaluation.search import (LIST_LENGTH, QUERY_INSTRUCTION, RERANK_CANDIDATES, RERANK_MAX_LENGTH, RERANK_MAX_LENGTHS,
                               RERANK_MODEL, RERANK_REVISION, BM25Search, EmbeddingSearch, HybridSearch, RerankSearch,
                               load_reranker, random_search)
from evaluation.tokens import GENERATOR, GeneratorTokens

ROOT = Path(__file__).resolve().parent.parent
SQUAD = ROOT / "evaluation" / "squad"
FASTAPI = ROOT / "evaluation" / "fastapi"
QUESTION_FILES = ["questions.jsonl", "questions_handwritten.jsonl", "questions_edgecases.jsonl"]
CORPORA = {"squad": (SQUAD, QUESTION_FILES), "fastapi": (FASTAPI, ["questions.jsonl"]),
           "fastapi-written": (FASTAPI, ["generated/questions_full.jsonl"])}   # the question writer's set, same documents
GROUPS = {"sq": "SQuAD", "hw": "hand-written", "ec": "edge-case", "fa": "FastAPI", "qw": "tool-written"}   # edge cases are kept apart
SPLIT_BY_SOURCE = {"fa"}                              # one file, two writers: Kanwal's and LLM-written questions compared
CHUNKINGS = {"size-500": ("size", 500), "size-200": ("size", 200), "structure": ("structure", 500)}
METHODS = ["random", "BM25", "bge-small", "hybrid", "rerank"]
RERANK = {"model": RERANK_MODEL, "revision": RERANK_REVISION, "candidates": RERANK_CANDIDATES}   # the default run's
KS = [1, 3, 5, 10]
OVERLAP = 0.10
BUDGET = 2000                                         # tokens the generator reads (GRADING_RULES section 6)
TOO_FEW = 5                                           # groups smaller than this are shown as "too few to compare"
SPEED_ROUNDS = 5                                      # timed rounds after one discarded warm-up (Marina, PR #3)
SPEED_WINS = (2, 500)                                 # a tie goes to a setup 2x faster saving 500 ms per question (recommend)
SLOW = {"rerank"}                                   # seconds per question on a CPU: one timed round (time_once)
GRADING_CHECK = {"squad"}                             # proves the grading, never picks a strategy (Marina, PR #3)
ALL = "all"                                           # a config run's group of every answerable question (DECISIONS 2026-11-09)


def load_questions(split, corpus="squad", use_pooled=True, said=None):
    """The split's questions of a built-in corpus, each file's pooled key used where it matches (pooled_choice). said, a
    list, gets the line about each pooled key found."""
    folder, files = CORPORA[corpus]
    rows = []
    for name in files:
        path = folder / name
        if path.exists():
            rows_used, line = pooled_choice(path, folder / "docs", use_pooled)
            rows += rows_used
            if line and said is not None:
                said.append(line)
    return [r for r in rows if r["split"] == split]


POOLED = "_pooled"                                    # the pooled key of F sits next to it: F's name + "_pooled.jsonl"
KEY_FIELDS = {"gold", "gold_mode", "note"}            # what pooling may change in a row (evaluation/pool.py, pooled_row)


def pooled_file(path):
    path = Path(path)
    return path.with_name(f"{path.stem}{POOLED}.jsonl")


def file_lines(path):
    """A questions file's lines, as user_questions reads them (a byte order mark dropped; not splitlines(): JSON text may
    hold U+2028)."""
    return Path(path).read_text(encoding="utf-8-sig").split("\n")


def pooled_problem(original, lines, texts, name):
    """Why the pooled key's rows (lines) cannot stand in for the original rows, or None when they can: the same question
    ids, each with the same question text and every other field unchanged except the key and its note, every place of the
    original key still in it, and every row passing the checker's rules (GRADING_RULES section 8)."""
    rows, problems = check_rows(lines, texts, name)
    problems += duplicate_ids(rows)
    if problems:
        return f"{len(problems)} problem(s) by the checker's rules, the first: {problems[0]}"
    pooled = {r["id"]: r for r in rows}
    ids = [r["id"] for r in original]
    missing, extra = [i for i in ids if i not in pooled], [i for i in pooled if i not in set(ids)]
    if missing or extra:
        return (f"not the same questions: {len(missing)} missing" + (f" ({', '.join(missing[:5])})" if missing else "")
                + f", {len(extra)} extra" + (f" ({', '.join(extra[:5])})" if extra else ""))
    for o in original:
        p = pooled[o["id"]]
        if p["question"] != o["question"]:
            return f"{o['id']}: the question text differs"
        changed = sorted(k for k in set(o) | set(p) if k not in KEY_FIELDS and o.get(k) != p.get(k))
        if changed:
            return f"{o['id']}: {', '.join(changed)} differ"
        if not {(g["doc"], g["start"], g["end"]) for g in o["gold"]} <= {(g["doc"], g["start"], g["end"]) for g in p["gold"]}:
            return f"{o['id']}: a place of the original key is missing from the pooled key"
    return None


def pooled_choice(path, docs, use_pooled=True):
    """The rows to grade from one questions file (every split), and the line about its pooled key for the console and
    REPORT.md (None when it has none). The pooled key is used only when it matches (pooled_problem); otherwise the key
    written in advance is used, and the line says why, never silently."""
    path, pooled = Path(path), pooled_file(path)
    original = [json.loads(line) for line in file_lines(path) if line.strip()]
    if not pooled.exists():
        return original, None
    if not use_pooled:
        return original, (f"Pooled key not used: {shown(pooled)} exists, but pooled keys are turned off (--no-pooled or "
                          f"report.use_pooled = false); graded with {shown(path)}.")
    lines = file_lines(pooled)
    problem = pooled_problem(original, lines, read_documents(docs), shown(pooled))
    if problem:
        return original, (f"Pooled key NOT used: {shown(pooled)} does not match {shown(path)} ({problem}); graded with "
                          f"{shown(path)}, the key written in advance.")
    rows = [json.loads(line) for line in lines if line.strip()]
    by_id = {r["id"]: r for r in rows}
    added = {o["id"]: len(by_id[o["id"]]["gold"]) - len(o["gold"]) for o in original}
    return [by_id[o["id"]] for o in original], (
        f"Pooled key used: graded with {shown(pooled)} instead of {shown(path)}; pooling added {sum(added.values())} "
        f"place(s) to the keys of {sum(n > 0 for n in added.values())} of {len(original)} questions.")


def grade(row, ranked, tokens=None, ks=KS, budget=BUDGET):
    """Every score for one question and one ranked list."""
    out = {f"top{k}": found_at_k(row, ranked, k) for k in ks}
    out["rr"] = reciprocal_rank(row, ranked)
    out["fully10"] = found_at_k(row, ranked, 10, span_test=is_fully_covered)
    out["touched10"] = found_at_k(row, ranked, 10, span_test=is_touched)
    out["pieces10"] = share_at_k(row, ranked, 10)                    # share of needed pieces in the top 10
    if tokens is not None:
        out["budget"] = found_within_budget(row, ranked, budget, tokens.count, tokens.keep_end)
    out["rank"] = round(1 / out["rr"]) if out["rr"] else None          # 1..10, or None if not in the top 10
    return out


def answer_shape(q):
    """"one place" when any one marked passage answers the question; "several pieces" when it needs pieces from
    different places (gold_mode all). Kanwal, 2026-10-24: does chunk size matter differently for the two?"""
    return "several pieces" if q.get("gold_mode", "any").lower() == "all" else "one place"


def group_of(q):
    """The results group of a question: its file (id prefix), and for FastAPI also who wrote it. An unknown prefix is
    its own group, so a new question file never stops the run."""
    prefix = q["id"][:2]
    name = GROUPS.get(prefix, prefix)
    return f"{name} {q['source']}" if prefix in SPLIT_BY_SOURCE else name


def make_slices(rows):
    """The slices a table is printed for: every group, then every where / kind / tag value when there is more than one.
    A question has one kind but zero or more tags, so a question with two tags appears in both tag slices."""
    slices = [("group", g) for g in sorted({r["group"] for r in rows})]
    for label in ("shape", "where", "kind"):
        values = sorted({r[label] for r in rows if r[label]})
        if len(values) > 1:
            slices += [(label, v) for v in values]
    slices += [("tag", t) for t in sorted({t for r in rows for t in r["tags"].split(";") if t})]
    return slices


def in_slice(row, label, value):
    return bool(value) and value in row["tags"].split(";") if label == "tag" else row[label] == value


def group_by_source(name, questions):
    """The results group of a question from a config's questions file: the corpus name, split by who wrote the question
    (its source) when the file holds more than one writer, as the FastAPI file is. Ids can be anything in a user's file,
    so they don't name groups there."""
    several = len({q["source"] for q in questions}) > 1
    return lambda q: f"{name} {q['source']}" if several else name


def unanswerable_counts(questions, group=group_of):
    """Unanswerable questions per group and per tag: they have no answer location, so they are counted, not scored."""
    counts = {}
    for q in questions:
        if not q["gold"]:
            for key in [group(q)] + [f"tag {t}" for t in q.get("tags") or []]:
                counts[key] = counts.get(key, 0) + 1
    return counts


CHUNKING_NAMES = {"size-500": "500-token chunks", "size-200": "200-token chunks", "structure": "structure chunks"}
METHOD_NAMES = {"BM25": "keyword (BM25)", "bge-small": "meaning (bge-small)", "hybrid": "hybrid (keyword + meaning)",
                "rerank": "hybrid + re-ranker"}
HOW_TO_READ = """## How to read this

Each question has its answer marked in the documents. A search method returns a ranked list of text chunks; the
question counts as **found** when the returned text holds at least half of the marked answer.

- **Found within budget** (the main score): the share of questions whose answer is inside the first {budget} tokens of
  search results, about what an AI answer-writer would read. Every chunking gets the same amount of text, so big and
  small chunks are compared fairly.
- **Top {top}**: the share of questions whose answer is in the first {top} chunks.
- **MRR**: how high the answer sits on average: 1.00 = always first, 0.50 = second on average, 0 = never in the top 10.
- **Gap to best [range]**: how far behind the best-scoring setup, in the main score. The range is where the gap would
  likely fall with a different set of similar questions (95% paired bootstrap). A range that includes 0 means the
  gap could be luck: **not clearly worse**. That is not the same as "as good".
- **Won / lost**: questions this setup found within the budget and the best-scoring setup didn't, and the other way round.
- **Recommended**: the setup with the best main score (then higher MRR, then faster). One exception: a setup not
  clearly worse that is at least {faster:g}x faster in every timed round (its slowest round below the best's fastest)
  and saves at least {saved:g} ms per question is recommended instead; the gaps are still measured against the best score.
- **Speed**: the median search time across {rounds} timed rounds after a discarded warm-up round, with the fastest and
  slowest round in brackets. Re-ranking takes seconds per question, so it is timed in one round (after a warm-up call).
- **Cheaper alternative**: a setup not clearly worse than the recommended one and at least twice as fast in every
  round. Information only. Search speeds here are a few to ~100 ms, small next to an AI writing an answer (seconds);
  re-ranking takes seconds itself.
  All methods run locally, cost $0.
- **Where the answer sits**: the document element holding the marked answer (text, code, list, table, box);
  **mixed** = an answer whose pieces sit in different element types, e.g. a sentence and a code block.

Top {top} and MRR count chunks, not text, so they favour big chunks ({top} big chunks hold more text than {top} small ones);
that is why the main score is the budget. Unanswerable questions (no answer in the documents) are not scored here;
they are graded when answers are written. Groups are small, so results are directional, not proof.
"""


def report_k(ks):
    """The "Top k" column of REPORT.md: top 5, or the largest k asked for when 5 isn't one of them."""
    return 5 if 5 in ks else max(ks)


def grading_check_section(title, rows, top=5):
    """A corpus that only proves the grading works: its scores per group, with no recommendation or verdict."""
    lines = ["", f"## {title}: grading check, not used to pick a strategy", "",
             "These rows show the grading behaves as expected and how the person who wrote a question changes the scores; the "
             "strategy comparison comes from the other corpus.", "",
             f"| Questions | Chunking | Search | Found within budget | Top {top} | MRR |", "|---|---|---|---|---|---|"]
    for group in dict.fromkeys(r["group"] for r in rows):
        mine = [r for r in rows if r["group"] == group]
        n = len({r["id"] for r in mine})
        if n < TOO_FEW:
            lines.append(f"| {group} ({n}) | too few to compare | | | | |")
            continue
        configs = dict.fromkeys((r["chunking"], r["method"]) for r in mine if r["method"] != "random")
        for c, m in configs:
            sel = [r for r in mine if (r["chunking"], r["method"]) == (c, m)]
            lines.append(f"| {group} ({n}) | {CHUNKING_NAMES[c]} | {METHOD_NAMES[m]} | "
                         f"{statistics.mean(float(r['budget']) for r in sel):.0%} | "
                         f"{statistics.mean(float(r[f'top{top}']) for r in sel):.0%} | "
                         f"{statistics.mean(r['rr'] for r in sel):.2f} |")
    return lines


def confirmation_lines(by_group, group):
    """The Yes / No count of a group's confirmation questions (evaluation/confirmation.py); ALL sums every group."""
    if group != ALL:
        return confirmation.report_lines(by_group.get(group))
    total = {k: sum(c[k] for c in by_group.values()) for k in ("n", "Yes", "No", "other")}
    return confirmation.report_lines(total)


def write_report(path, split, per_question, recommendations, skipped_by_corpus, unread_by_corpus=None,
                 grading_check=GRADING_CHECK, budget=BUDGET, top_k=5, confirmations=None, pooled=None,
                 speed_wins=SPEED_WINS):
    """A short, plain-language results page (REPORT.md): one section per question group with the recommendation, all
    setups ranked, and where the recommended setup struggles. The numbers come from the same rows as the CSV files.
    top_k = the k of the "Top k" column. confirmations = {corpus: confirmation.counts per group}. pooled = the lines about
    pooled keys found (pooled_choice): used, or why not."""
    confirmations = confirmations or {}
    corpus_names = {"squad": "SQuAD", "fastapi": "FastAPI docs"}
    lines = [f"# Retrieval results ({split} questions, {datetime.now():%Y-%m-%d %H:%M})", "",
             HOW_TO_READ.format(budget=budget, rounds=SPEED_ROUNDS, top=top_k, faster=speed_wins[0], saved=speed_wins[1])]
    lines += [x for line in pooled or [] for x in ("", f"**{line}**")]
    for corpus, unread in (unread_by_corpus or {}).items():
        if unread:
            lines += ["", f"**Not read: {corpus_names.get(corpus, corpus)} has files no parser reads yet ("
                      + ", ".join(f"{n} x {ext}" for ext, n in unread.items()) + "); they are not part of these results.**"]
    for corpus in dict.fromkeys(r["corpus"] for r in per_question):
        if corpus in grading_check:
            lines += grading_check_section(corpus_names.get(corpus, corpus),
                                           [r for r in per_question if r["corpus"] == corpus], top_k)
            for group, c in confirmations.get(corpus, {}).items():
                lines += [x for line in confirmation.report_lines(c) for x in ("", f"{group}: {line}")]
            continue
        sectioned = {r["group"] for r in recommendations if r["corpus"] == corpus}
        for group, c in confirmations.get(corpus, {}).items():           # a group too small for a section still gets its count
            if group not in sectioned:
                lines += [x for line in confirmation.report_lines(c) for x in ("", f"{group}: {line}")]
        for group in dict.fromkeys(r["group"] for r in recommendations if r["corpus"] == corpus):
            recs = [r for r in recommendations if r["corpus"] == corpus and r["group"] == group]
            rows = [r for r in per_question if r["corpus"] == corpus and group in (ALL, r["group"])]
            best, = [r for r in recs if r["recommended"]]
            top_row = next((r for r in recs if r.get("score_pick")), best)      # the best score: the yardstick
            tied = [r for r in recs if r["tied_with_best"] and not r["recommended"]]
            cheaper = [r for r in recs if r["cheaper_alternative"]]
            worse = [r for r in recs if not r["tied_with_best"]]
            name = lambda r: f"{CHUNKING_NAMES[r['chunking']]} + {METHOD_NAMES[r['method']]}"
            skipped = skipped_by_corpus.get(corpus, {}).get(group, 0)
            title = corpus_names.get(corpus, corpus)
            label = "dataset" if group == title else group.removeprefix("FastAPI ").removeprefix(f"{title} ").strip()
            lines += ["", f"## {title}: {label} questions "
                          f"({best['n']} answerable{f', {skipped} unanswerable not scored' if skipped else ''}; "
                          f"one question = {100 / best['n']:.1f} points)", "",
                      f"**Recommended: {name(best)}.** Found within budget for {best['budget']:.0%} of questions, "
                      f"MRR {best['mrr']:.2f}, {best['median_ms']:.0f} ms per question. "
                      f"{len(tied)} other setup{'s' if len(tied) != 1 else ''} not clearly worse than the best score "
                      f"(can't be told apart from it on these questions); {len(worse)} clearly worse."
                      + ("".join(f" Cheaper alternative: {name(r)}, {r['budget']:.0%} "
                                 f"({100 * r['gap_to_best']:.0f} points behind), "
                                 f"{r['times_faster']:.0f}x faster or more in every round; not clearly worse here, "
                                 f"not proven as good." for r in cheaper[:2]) if cheaper else "")
                      + "".join(f" Speed decided: {name(r)} scored {r['budget']:.0%} (MRR {r['mrr']:.2f}), a gap that "
                                f"could be luck, at {r['median_ms']:.0f} ms per question, so the much faster setup is "
                                f"recommended." for r in recs if r.get("score_pick") and not r["recommended"]), ""]
            for line in confirmation_lines(confirmations.get(corpus, {}), group):
                lines += [line, ""]
            lines += [f"| Chunking | Search | Found within budget | Top {top_k} | MRR | Speed | Won / lost vs best | "
                      "Gap to best [range] | Verdict |",
                      "|---|---|---|---|---|---|---|---|---|"]
            found = {(x["id"], x["chunking"], x["method"]): float(x["budget"]) for x in rows}
            ids = sorted({x["id"] for x in rows})
            for r in recs:
                mine = [x for x in rows if (x["chunking"], x["method"]) == (r["chunking"], r["method"])]
                share_top = statistics.mean(float(x[f"top{top_k}"]) for x in mine)
                me, top = (r["chunking"], r["method"]), (top_row["chunking"], top_row["method"])
                won = sum(found[(i, *me)] > found[(i, *top)] for i in ids)
                lost = sum(found[(i, *me)] < found[(i, *top)] for i in ids)
                verdict = ("**recommended**" if r["recommended"] else "not clearly worse, cheaper" if r["cheaper_alternative"]
                           else "not clearly worse" if r["tied_with_best"] else "worse")
                lines.append(f"| {CHUNKING_NAMES[r['chunking']]} | {METHOD_NAMES[r['method']]} | {r['budget']:.0%} | "
                             f"{share_top:.0%} | {r['mrr']:.2f} | {r['median_ms']:.0f} ms ({r['ms_low']:.0f}-{r['ms_high']:.0f}) | "
                             f"{'-' if r is top_row else f'{won} / {lost}'} | "
                             f"{r['gap_to_best']:+.2f} [{r['gap_low']:+.2f}, {r['gap_high']:+.2f}] | {verdict} |")
            mine = [x for x in rows if (x["chunking"], x["method"]) == (best["chunking"], best["method"])]
            parts = []
            for label, values in (("answer", {x["shape"] for x in mine}),
                                  ("kind", {x["kind"] for x in mine if x["kind"]}),
                                  ("tag", {t for x in mine for t in x["tags"].split(";") if t}),
                                  ("where", {x["where"] for x in mine if x["where"]})):
                for v in sorted(values):
                    key = "shape" if label == "answer" else label
                    sel = [x for x in mine if (v in x["tags"].split(";") if label == "tag" else x[key] == v)]
                    parts.append((statistics.mean(float(x["budget"]) for x in sel), label, v, len(sel),
                                  sum(float(x["budget"]) for x in sel)))
            if parts:
                lines += ["", "Where the recommended setup does best and worst (found within budget; groups under "
                              f"{TOO_FEW} questions are examples, too few to compare):", ""]
                lines += [f"- {label} = {v} ({n} questions): {s:.0%}" if n >= TOO_FEW
                          else f"- {label} = {v}: {k:.0f} of {n} (too few to compare)"
                          for s, label, v, n, k in sorted(parts, key=lambda p: (p[3] < TOO_FEW, p[0]))]
            missed = sorted((x for x in mine if not x["budget"]), key=lambda x: x["id"])   # Marina, PR #4: which ones failed
            lines += ["", f"Questions the recommended setup missed ({len(missed)} of {len(mine)}: not found within the "
                          "budget; per_question.csv has every setup's result for each question):", ""]
            lines += [f"- {x['id']}: {' '.join(x.get('question', '').split())} (kind: {x['kind'] or '-'}; "
                      f"answer in: {x['where'] or '-'}; files: {x.get('answer_files', '').replace(';', ', ') or '-'})"
                      for x in missed] or ["- none"]
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def summarize(results, ks=KS):
    n = len(results)
    s = {"n": n}
    for key in [f"top{k}" for k in ks] + ["fully10", "touched10", "pieces10", "budget"]:
        if key in results[0]:
            s[key] = sum(r[key] for r in results) / n
    s["mrr"] = sum(r["rr"] for r in results) / n
    return s


def sign_test(better, worse):
    """Two-sided sign test: the chance of a split at least this uneven if both methods were equally good."""
    n = better + worse
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(better, worse) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


ROUNDS = 10000                                        # bootstrap rounds; seeded, so a run repeats exactly


def paired_bootstrap(a, b, rounds=ROUNDS, seed=42):
    """How sure is the gap between two methods on the same questions? (Marina: "margins of error so you can see which
    differences are real"; DECISIONS 2026-10-24.) a[i] and b[i] are the two methods' scores on question i.
    Each round draws len(a) questions at random WITH replacement (a question can come twice, another not at all: a
    slightly different question set we might have written) and averages the per-question differences a - b.
    Returns (gap on the real questions, low, high): the middle 95% of the rounds' gaps. If low > 0, a is better
    whatever the question mix; if the range holds 0, the gap could be luck."""
    diffs = [x - y for x, y in zip(a, b, strict=True)]
    n = len(diffs)
    if n == 0:
        return 0.0, 0.0, 0.0
    rng = random.Random(seed)
    gaps = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(rounds))
    return sum(diffs) / n, gaps[int(0.025 * rounds)], gaps[int(0.975 * rounds) - 1]


def time_searches(searches, args, rounds=SPEED_ROUNDS):
    """Search speed over repeated rounds (Marina, PR #3: "Something could be 2x as fast on a single run but not over
    repeated runs"; DECISIONS 2026-10-28). searches = {method: function}; args = {method: [its input per question]}.
    Every method runs on every question in turn, so background load hits them alike. The first round warms up and is
    discarded. Returns {method: [[ms per question] per round]}."""
    kept = {m: [] for m in searches}
    for r in range(rounds + 1):
        this = {m: [] for m in searches}
        for i in range(len(next(iter(args.values())))):
            for m, search in searches.items():
                t0 = time.perf_counter()
                search(args[m][i])
                this[m].append(1000 * (time.perf_counter() - t0))
        if r:
            for m in searches:
                kept[m].append(this[m])
    return kept


def time_once(search, inputs):
    """A search too slow to repeat (SLOW): one warm-up call on the first question, discarded, then one timed call per
    question, whose ranked list is also the one graded. Returns ([ranked list per question], [ms per question])."""
    if inputs:
        search(inputs[0])
    ranked, ms = [], []
    for x in inputs:
        t0 = time.perf_counter()
        ranked.append(search(x))
        ms.append(1000 * (time.perf_counter() - t0))
    return ranked, ms


def recommend(rows, speed_rounds, faster=SPEED_WINS[0], min_saved_ms=SPEED_WINS[1]):
    """Pick the configuration (chunking + method) for one group of questions (DECISIONS 2026-10-24):
    1. main score = found within the text budget (the same amount of text from every chunking: fair);
    2. recommend the best one: highest budget score, then higher MRR, then faster (DECISIONS 2026-10-24, revised:
       the first rule, "fastest of those tied with the best", recommended a setup 14 points worse to save 3 ms);
    3. every setup whose gap to the best could be luck (paired bootstrap range holds 0) is "tied with the best", and
       a tied setup at least twice as fast as the best in every timed round is listed as a cheaper alternative;
    4. speed decides a tie only when the speed gap is real and large (Marina, PR #4; DECISIONS 2026-11-10): among the
       setups tied with the best that are at least `faster` times faster in every timed round, whose slowest round beats
       the best's fastest, and that save at least `min_saved_ms` per question (a few ms are noise next to an AI answer),
       the one with the highest score (then MRR, then speed) is recommended instead. Gaps, ties and won/lost are always
       measured against the best score (DECISIONS 2026-11-16): speed changes only which setup is recommended, and
       "times faster" is then measured against the recommended one. "score_pick" marks the best-scoring setup.
    rows = per-question results of one group (all chunkings and methods); speed_rounds[(chunking, method)] = median ms
    per timed round, in round order, so two setups are compared within the same round.
    Random order is a ruler check, never a candidate. Returns a list of dicts, best score first."""
    configs = sorted({(r["chunking"], r["method"]) for r in rows if r["method"] != "random"})
    speed_ms = {c: statistics.median(speed_rounds[c]) for c in configs}
    score = {c: {r["id"]: float(r["budget"]) for r in rows if (r["chunking"], r["method"]) == c} for c in configs}
    mrr = {c: statistics.mean(r["rr"] for r in rows if (r["chunking"], r["method"]) == c) for c in configs}
    mean = {c: statistics.mean(score[c].values()) for c in configs}
    by_score = max(configs, key=lambda c: (mean[c], mrr[c], -speed_ms[c]))
    ids = sorted(score[by_score])

    def times_faster(than, c):
        return min(b / max(m, 0.1) for b, m in zip(speed_rounds[than], speed_rounds[c], strict=True))

    out = []
    for c in sorted(configs, key=lambda c: (-mean[c], -mrr[c], speed_ms[c])):
        gap, low, high = paired_bootstrap([score[by_score][i] for i in ids], [score[c][i] for i in ids])
        out.append({"chunking": c[0], "method": c[1], "budget": mean[c], "mrr": mrr[c], "median_ms": speed_ms[c],
                    "ms_low": min(speed_rounds[c]), "ms_high": max(speed_rounds[c]),
                    "times_faster": times_faster(by_score, c), "gap_to_best": gap, "gap_low": low, "gap_high": high,
                    "tied_with_best": c == by_score or low <= 0, "score_pick": c == by_score})
    slow = min(speed_rounds[by_score])
    fast = [(o["chunking"], o["method"]) for o in out if o["tied_with_best"] and not o["score_pick"]
            and o["times_faster"] >= faster and o["ms_high"] < slow and speed_ms[by_score] - o["median_ms"] >= min_saved_ms]
    pick = fast[0] if fast else by_score               # out is in score order, so fast[0] is the best-scoring of them
    for o in out:
        c = (o["chunking"], o["method"])
        o["recommended"] = c == pick
        o["times_faster"] = times_faster(pick, c)
        o["cheaper_alternative"] = o["tied_with_best"] and not o["recommended"] and o["times_faster"] >= 2
    return out


def print_table(title, rows, methods=METHODS, ks=KS):
    """One table: a line per method, for one slice of questions (rows = per-question results)."""
    n = len({r["id"] for r in rows})
    if n < TOO_FEW:
        print(f"  {title}: n = {n}, too few to compare")
        return []
    print(f"\n  {title} (n = {n}; one question = {100 / n:.1f} points)")
    width = {k: len(f"top {k}") + 1 for k in ks}                   # top 1 .. top 5: 6 wide, top 10: 7
    print(f"    {'method':10} " + " ".join(f"{f'top {k}':>{width[k]}}" for k in ks)
          + f" {'MRR':>6} {'fully':>6} {'touched':>8} {'pieces':>7} {'budget':>7}")
    out, base = [], {r["id"]: r["rr"] for r in rows if r["method"] == "BM25"}
    for m in methods:
        mine = [r for r in rows if r["method"] == m]
        if not mine:
            continue
        s = summarize(mine, ks)
        vs = ""
        if m != "BM25" and base:
            better = sum(r["rr"] > base[r["id"]] for r in mine)
            worse = sum(r["rr"] < base[r["id"]] for r in mine)
            gap, low, high = paired_bootstrap([r["rr"] for r in mine], [base[r["id"]] for r in mine])
            s.update(vs_bm25_better=better, vs_bm25_worse=worse, vs_bm25_p=sign_test(better, worse),
                     vs_bm25_mrr_gap=gap, vs_bm25_mrr_low=low, vs_bm25_mrr_high=high)
            vs = (f"   vs BM25: better {better}, worse {worse}, p = {s['vs_bm25_p']:.2f}; "
                  f"MRR {gap:+.2f} [{low:+.2f}, {high:+.2f}]")
        print(f"    {m:10} " + " ".join(f"{s[f'top{k}']:{width[k]}.0%}" for k in ks) + f" {s['mrr']:6.2f} "
              f"{s['fully10']:6.0%} {s['touched10']:8.0%} {s['pieces10']:7.0%} {s.get('budget', 0):7.0%}{vs}")
        out.append({"slice": title, "method": m, **s})
    return out


NO_QUESTIONS = """No questions file in {config} (corpus.questions is empty), so there is nothing to score yet.
The scores need test questions whose answers are marked in your documents: the file name and the character positions of
each answer (one JSON row per question; the format is in evaluation/GRADING_RULES.md section 8, and
evaluation/fastapi/questions.jsonl has examples). Two ways to get them:
  - write them yourself, about 10 to 20 questions a user of these documents would really ask, and mark where each
    answer is;
  - let the question writer write them (evaluation/writer/, README): a paid step that calls OpenAI, Anthropic and JEV
    models, and today reads documents placed in evaluation/<name>/docs.
Then name the file in corpus.questions and run again."""
SHOWN_PROBLEMS = 20                                   # a long problem list is cut here, with the total


def shown(path):
    """A path as printed: inside this repo relative to it, elsewhere in full."""
    path = Path(path)
    return path.relative_to(ROOT) if path.is_relative_to(ROOT) else path


def read_documents(folder):
    """{file name: text} of every file a parser reads, as stored on disk (no line-ending translation)."""
    return {p.name: open(p, encoding="utf-8", newline="").read() for p in sorted(Path(folder).iterdir())
            if p.is_file() and p.suffix.lower() in READABLE}


def user_questions(path, docs, split):
    """A config's questions file, checked with the same rules as check_questions.py (every span must slice its file
    exactly), then cut to the split. Stops with the problems listed, never with a traceback."""
    texts = read_documents(docs)
    try:
        lines = Path(path).read_text(encoding="utf-8-sig").split("\n")   # not splitlines(): JSON text may hold U+2028
    except UnicodeDecodeError:
        raise SystemExit(f"{path} is not UTF-8 text: save it as UTF-8 and run again.") from None
    rows, problems = check_rows(lines, texts, Path(path).name)
    problems += duplicate_ids(rows)
    if problems:
        more = f"\n  ... and {len(problems) - SHOWN_PROBLEMS} more" if len(problems) > SHOWN_PROBLEMS else ""
        raise SystemExit(f"The questions file {path} has {len(problems)} problem(s); nothing was scored. The rules are in "
                         f"evaluation/GRADING_RULES.md section 8.\n  " + "\n  ".join(problems[:SHOWN_PROBLEMS]) + more)
    if not rows:
        raise SystemExit(f"The questions file {path} holds no questions.")
    crlf = line_ending_problems(texts, shown(docs))
    if crlf:
        print(f"Note: {len(crlf)} document(s) use Windows line endings (\\r\\n). The answer positions are read from the files "
              "as stored, so they stay exact; keep the files unchanged after marking answers.")
    mine = [r for r in rows if r["split"] == split]
    if not any(q["gold"] for q in mine):
        raise SystemExit(f"No answerable questions in the {split} split of {path} ({len(rows)} rows in all): nothing to "
                         f"score. Set corpus.split, or the rows' \"split\" field.")
    return mine


def default_plan(args):
    """What to run when no config is given: today's built-in corpora and settings, exactly as before."""
    corpora = list(CORPORA) if args.corpus == "all" else [args.corpus]
    said = []
    work = {c: load_questions(args.split, c, use_pooled=not args.no_pooled, said=said) for c in corpora}
    if not any(q["gold"] for qs in work.values() for q in qs):
        raise SystemExit(f"No answerable questions in the {args.split} split: nothing to score.")
    for line in said:
        print(line)
    return {"split": args.split, "chunkings": list(CHUNKINGS) if args.chunking == "all" else [args.chunking], "pooled": said,
            "methods": [m for m in METHODS if m in (args.methods or METHODS)], "ks": KS, "budget": BUDGET,
            "tokenizer": GENERATOR, "results": ROOT / "results",
            "folder": args.split, "grading_check": GRADING_CHECK, "settings": None, "rerank": RERANK, "speed_wins": SPEED_WINS,
            "corpora": {c: {"docs": CORPORA[c][0] / "docs", "files": [CORPORA[c][0] / f for f in CORPORA[c][1]],
                            "questions": work[c], "group": group_of} for c in corpora}}


def config_plan(path, no_pooled=False):
    """What to run from a config file: one documents folder, one questions file (or its pooled key, when it matches and
    report.use_pooled is on), the config's settings."""
    try:
        settings = cfg.load(path)
    except cfg.ConfigError as e:
        raise SystemExit(f"Config problem: {e}") from None
    c, s = settings["corpus"], settings["search"]
    if not c["questions"]:
        raise SystemExit(NO_QUESTIONS.format(config=path))
    questions = user_questions(c["questions"], c["documents"], c["split"])
    rows, line = pooled_choice(c["questions"], c["documents"], settings["report"]["use_pooled"] and not no_pooled)
    said = [line] if line else []
    if line:
        print(line)
        ids = {q["id"] for q in questions}
        questions = [r for r in rows if r["id"] in ids]                # the same rows, with the pooled key when used
    folders = [p.name for p in sorted(Path(c["documents"]).iterdir()) if p.is_dir()]
    if folders:
        print(f"Note: only files directly in {c['documents']} are read; {len(folders)} subfolder(s) are not: "
              + ", ".join(folders[:5]) + (", ..." if len(folders) > 5 else ""))
    return {"split": c["split"], "chunkings": s["chunkings"], "methods": [m for m in METHODS if m in s["methods"]],
            "ks": s["ks"], "budget": s["budget_tokens"], "tokenizer": s["budget_tokenizer"],
            "results": Path(settings["report"]["results_folder"]), "folder": f"{c['name']}_{c['split']}",
            "grading_check": set(), "settings": settings, "config": Path(path).resolve(), "all_group": True, "pooled": said,
            "rerank": {"model": s["rerank_model"], "revision": s["rerank_revision"], "candidates": s["rerank_candidates"]},
            "speed_wins": (settings["report"]["speed_wins_times"], settings["report"]["speed_wins_ms"]),
            "corpora": {c["name"]: {"docs": Path(c["documents"]), "files": [Path(c["questions"])], "questions": questions,
                                    "group": group_by_source(c["name"], questions)}}}


def new_folder(parent, name):
    """A new results folder; never an earlier run's (a second run in the same second gets "_2")."""
    out, n = Path(parent) / name, 1
    while out.exists():
        n += 1
        out = Path(parent) / f"{name}_{n}"
    out.mkdir(parents=True)
    return out


def pick(recommendations, corpus, group=""):
    """The recommended setup the winning-configuration file is built from, by the run's own rule (recommend()): for the
    named question group, or by default on all answerable questions together (the "all" group; DECISIONS 2026-11-09,
    "Which questions pick the winner"). A run with one question group has no "all" group: that group is all of them.
    None when no group was big enough to compare."""
    best = [r for r in recommendations if r["corpus"] == corpus and r["recommended"] and (not group or r["group"] == group)]
    return min(best, key=lambda r: (r["group"] != ALL, -r["n"], r["group"]), default=None)


def setup_name(r):
    return f"{CHUNKING_NAMES[r['chunking']]} + {METHOD_NAMES.get(r['method'], r['method'])}"


def questions_named(r, split):
    """Which questions a recommendation was picked on, in words."""
    if r["group"] == ALL:
        return f"all {r['n']} answerable {split} questions together (every question group)"
    return f"the \"{r['group']}\" questions, {r['n']} answerable {split} questions"


def winner_header(best, recs, others, split, budget, out_dir):
    """The comments at the top of winning_config.toml: what was picked, on which questions, by how much, and how sure;
    then each other group's own pick."""
    tied = [r for r in recs if r["tied_with_best"] and not r["recommended"]]
    worse = [r for r in recs if not r["tied_with_best"]]
    lines = [f"Winning configuration, written by python -m evaluation.run on {datetime.now():%Y-%m-%d %H:%M}.",
             "Run it again with: python -m evaluation.run --config <this file>",
             "",
             f"Recommended: {setup_name(best)} (search.chunkings and search.methods below).",
             f"Picked on: {questions_named(best, split)}.",
             "Rule (REPORT.md, \"How to read this\"): the best found-within-budget score, then the higher MRR, then the faster;",
             "a setup not clearly worse that is much faster in every round (speed_wins_times, speed_wins_ms) wins instead.",
             f"Score: found within the {budget:,}-token budget for {best['budget']:.0%} of these questions; MRR "
             f"{best['mrr']:.2f}; {best['median_ms']:.0f} ms per question (median).",
             f"Margin of error: {len(tied)} other setup{'s' if len(tied) != 1 else ''} not clearly worse than the best score "
             f"(the 95% bootstrap range of the gap holds 0, so the gap could be luck), {len(worse)} clearly worse."]
    lines += [f"  not clearly worse: {setup_name(r)}, {r['budget']:.0%}, behind the best score by {r['gap_to_best']:+.2f} "
              f"[{r['gap_low']:+.2f}, {r['gap_high']:+.2f}]" + (", cheaper alternative (2x faster or more in every round)"
                                                               if r["cheaper_alternative"] else "") for r in tied]
    lines += ["Results are directional, not proof: with few questions, setups close to this one may do as well."]
    lines += [(f"All questions together ({r['n']} answerable)" if r["group"] == ALL else
               f"Question group \"{r['group']}\" on its own ({r['n']} answerable)")
              + f" picked {setup_name(r)}, {r['budget']:.0%}." for r in others]
    lines += [f"Results folder: {Path(out_dir).as_posix()}"]
    return lines


def winning_config(settings, best, recs, others, split, out_dir):
    """winning_config.toml's text: the run's own settings, with search narrowed to the recommended chunking and method,
    in the config file's format so it can be fed back."""
    win = {s: dict(keys) for s, keys in settings.items()}
    win["search"]["chunkings"], win["search"]["methods"] = [best["chunking"]], [best["method"]]
    notes = {("search", "chunkings"): "recommended", ("search", "methods"): "recommended"}
    header = winner_header(best, recs, others, split, settings["search"]["budget_tokens"], out_dir)
    return cfg.to_toml(win, header, notes)


def export_winner(plan, recommendations, out_dir):
    """Write winning_config.toml after a config run, and say so in REPORT.md. Prints why when there is no winner."""
    corpus = next(iter(plan["corpora"]))
    group = plan["settings"]["report"]["pick_group"]
    best = pick(recommendations, corpus, group)
    if best is None:
        groups = sorted({r["group"] for r in recommendations if r["corpus"] == corpus})
        why = (f"report.pick_group = \"{group}\" is not a question group with a recommendation (groups: {groups or 'none'})"
               if group else f"no question group has {TOO_FEW} or more answerable questions to compare")
        print(f"No winning_config.toml: {why}.")
        return None
    recs = [r for r in recommendations if r["corpus"] == corpus and r["group"] == best["group"]]
    others = [r for r in recommendations if r["corpus"] == corpus and r["recommended"] and r["group"] != best["group"]]
    path = out_dir / "winning_config.toml"
    path.write_text(winning_config(plan["settings"], best, recs, others, plan["split"], out_dir), encoding="utf-8")
    own = "".join(f"\n- {'all questions together' if r['group'] == ALL else r['group']} ({r['n']} answerable): "
                  f"{setup_name(r)}, {r['budget']:.0%} found within budget" for r in others)
    with open(out_dir / "REPORT.md", "a", encoding="utf-8") as f:
        f.write(f"\n## Winning configuration\n\n`winning_config.toml` in this folder: {setup_name(best)}, picked on "
                f"{questions_named(best, plan['split'])}. It is the config this run used, with the search narrowed "
                f"to that setup; run it again with `python -m evaluation.run --config winning_config.toml`.\n"
                + (f"\nEach other group's own pick (its section above has the details):\n{own}\n" if others else ""))
    return path


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "holdout"])
    ap.add_argument("--corpus", choices=["all"] + list(CORPORA))
    ap.add_argument("--chunking", choices=["all"] + list(CHUNKINGS))
    ap.add_argument("--methods", nargs="+", choices=METHODS,
                    help="only these searches (default: all); e.g. CI leaves out rerank, whose model is a large download")
    ap.add_argument("--config", help="a TOML file naming your documents folder, questions file and settings "
                                     "(config.example.toml); the other options then come from it")
    ap.add_argument("--mode", choices=["fast", "full"], default="fast",
                    help="fast: retrieval scores only (free); full: also answers from every compared setup and the judge "
                         "(paid; needs --config, refuses unless spending.budget_usd covers the estimate)")
    ap.add_argument("--resume", help="full mode: a results folder a stopped full run left; only what it misses is paid for")
    ap.add_argument("--no-pooled", action="store_true",
                    help="grade with the keys written in advance even where a matching pooled key (<file>_pooled.jsonl) "
                         "exists (config: report.use_pooled = false)")
    args = ap.parse_args(argv)
    if args.mode == "full" and not args.config:
        ap.error("--mode full needs --config: the generator, judge and spending budget are set there")
    if args.resume and args.mode != "full":
        ap.error("--resume finishes a stopped full run: use it with --mode full")
    if args.config:
        if args.split or args.corpus or args.chunking or args.methods:
            ap.error("--config names the split, corpus, chunkings and methods itself: use it without --split, --corpus, "
                     "--chunking, --methods")
        plan = config_plan(args.config, args.no_pooled)
    else:
        args.split, args.corpus, args.chunking = args.split or "dev", args.corpus or "all", args.chunking or "all"
        plan = default_plan(args)
    if args.mode == "full":
        from evaluation import full                                    # the paid steps load only when asked for
        return full.run_full(plan, args.resume)
    return run(plan)


def run(plan):
    """Chunk, search and grade every corpus of the plan; print the tables; save the results folder. Returns its path."""
    split, chunkings, methods, ks, budget = plan["split"], plan["chunkings"], plan["methods"], plan["ks"], plan["budget"]
    corpora = list(plan["corpora"])
    tok = load_tokenizer()
    try:
        gen = GeneratorTokens(plan["tokenizer"])
    except KeyError:
        raise SystemExit(f"search.budget_tokenizer = \"{plan['tokenizer']}\": tiktoken has no tokenizer for this model "
                         "name. Use an OpenAI model name such as gpt-4o-mini.") from None
    per_question, summary, speed, settings_chunks, recommendations, skipped_by_corpus = [], [], [], {}, [], {}
    unread_by_corpus, confirmations = {}, {}
    rr = plan.get("rerank", RERANK)
    reranker = load_reranker(rr["model"], rr["revision"]) if "rerank" in methods else None   # once: a large model
    print(f"Results: {split} split. Found in top k = answer in the first k chunks (half rule); MRR = average 1/rank;"
          f" fully / touched = every needed piece fully / at least partly in the top 10; pieces = average share of needed"
          f" pieces found in the top 10 (partial credit for list and multi-part answers); budget = found within the first {budget} {gen.name}"
          " tokens of results (fair across chunk sizes). Unanswerable questions are skipped (graded at the answer step).")
    for corpus in corpora:
        questions, group_of_q = plan["corpora"][corpus]["questions"], plan["corpora"][corpus]["group"]
        answerable = [q for q in questions if q["gold"]]
        if not answerable:
            missing = [f.relative_to(CORPORA[corpus][0]).as_posix() if corpus in CORPORA else str(f)
                       for f in plan["corpora"][corpus]["files"] if not f.exists()]
            why = f"question file not found: {', '.join(missing)}" if missing else f"no answerable {split} questions yet"
            print(f"\n=== {corpus}: {why}, skipped")
            continue
        folder = plan["corpora"][corpus]["docs"]
        texts = {p.name: open(p, encoding="utf-8", newline="").read() for p in sorted(folder.glob("*")) if p.suffix.lower() in READABLE}
        elements = {name: parse(name, text) for name, text in texts.items()}
        where = {q["id"]: answer_location(q, elements) for q in answerable}
        skipped_by_corpus[corpus] = {k: v for k, v in unanswerable_counts(questions, group_of_q).items() if not k.startswith("tag ")}
        confirmations[corpus] = confirmation.counts(questions, group_of_q)
        unread_by_corpus[corpus] = unreadable(folder)
        if unread_by_corpus[corpus]:
            print(f"WARNING {corpus}: files no parser reads yet were left out: "
                  + ", ".join(f"{n} x {ext}" for ext, n in unread_by_corpus[corpus].items()))
        speed_rounds = {}
        for chunking in chunkings:
            method, size = CHUNKINGS[chunking]
            chunks, _ = chunk_corpus(folder, tok, size, OVERLAP, method=method)
            settings_chunks[f"{corpus}/{chunking}"] = len(chunks)
            bm25 = BM25Search(chunks)
            bge = EmbeddingSearch(chunks) if {"bge-small", "hybrid", "rerank"} & set(methods) else None   # slow to load
            searches = {"random": lambda q: random_search(q["id"], chunks), "BM25": lambda q: bm25.search(q["question"]),
                        "bge-small": lambda q: bge.search(q["question"]),
                        "hybrid": HybridSearch(bm25, bge).search,
                        "rerank": RerankSearch(HybridSearch(bm25, bge), reranker, rr["candidates"]).search}
            searches = {m: searches[m] for m in methods}
            inputs = {m: [q if m in ("random", "BM25", "bge-small") else q["question"] for q in answerable] for m in methods}
            fast = [m for m in methods if m not in SLOW]
            times = time_searches({m: searches[m] for m in fast}, {m: inputs[m] for m in fast}) if fast else {}
            once = {}
            for m in methods:
                if m in SLOW:                                          # one timed round, its lists graded
                    once[m], ms = time_once(searches[m], inputs[m])
                    times[m] = [ms] * SPEED_ROUNDS                     # the same round in every slot recommend() compares
            rows = []
            for i, q in enumerate(answerable):
                for m in methods:
                    ranked = once[m][i] if m in once else searches[m](inputs[m][i])
                    rows.append({"corpus": corpus, "chunking": chunking, "id": q["id"], "question": q["question"],
                                 "answer_files": ";".join(dict.fromkeys(g["doc"] for g in q["gold"])), "group": group_of_q(q),
                                 "kind": q.get("kind", ""), "tags": ";".join(q.get("tags") or []),
                                 "shape": answer_shape(q), "where": where[q["id"]], "method": m,
                                 "ms": round(statistics.median(r[i] for r in times[m]), 2), **grade(q, ranked, gen, ks, budget)})
            per_question += rows
            skipped = ", ".join(f"{k} {v}" for k, v in sorted(unanswerable_counts(questions, group_of_q).items()))
            print(f"\n=== {corpus} / {chunking}: {len(chunks)} chunks, {len(answerable)} answerable questions, "
                  f"{len(questions) - len(answerable)} unanswerable skipped" + (f" ({skipped})" if skipped else ""))
            for label, value in make_slices(rows):
                part = [r for r in rows if in_slice(r, label, value)]
                if part:
                    for s in print_table(f"{label} = {value}", part, methods, ks):
                        summary.append({"corpus": corpus, "chunking": chunking, **s})
            per_round = {m: [statistics.median(r) for r in rounds] for m, rounds in times.items()}
            pooled = {m: sorted(x for r in (rounds[:1] if m in once else rounds) for x in r) for m, rounds in times.items()}
            line = ", ".join(f"{m} {statistics.median(per_round[m]):.1f} ms (p99 {t[max(0, math.ceil(0.99 * len(t)) - 1)]:.1f})"
                             for m, t in pooled.items())
            print(f"  search time per question, median over {SPEED_ROUNDS} rounds (p99): {line}; cost $0 (all local)"
                  + "".join(f"; {m}: one timed round (too slow to repeat)" for m in once))
            speed += [{"corpus": corpus, "chunking": chunking, "method": m, "median_ms": statistics.median(per_round[m]),
                       "fastest_round_ms": min(per_round[m]), "slowest_round_ms": max(per_round[m]),
                       "p99_ms": t[max(0, math.ceil(0.99 * len(t)) - 1)], "rounds": 1 if m in once else SPEED_ROUNDS}
                      for m, t in pooled.items()]
            speed_rounds.update({(chunking, m): v for m, v in per_round.items()})

        # recommendation per group, across every chunking x method (DECISIONS 2026-10-24)
        if corpus in plan["grading_check"]:
            print(f"\n=== {corpus}: grading check, no recommendation (the strategy comparison comes from FastAPI)")
            continue
        mine = [r for r in per_question if r["corpus"] == corpus]
        print(f"\n=== {corpus}: recommendation per group (main score = found within the {budget}-token budget; "
              f"[range] = 95% bootstrap range of the gap to the best; best score wins; tied = the gap could be luck)")
        groups = sorted({r["group"] for r in mine})
        if plan.get("all_group") and len(groups) > 1:              # a config run: all questions together pick the winner
            groups = [ALL] + groups
            skipped_by_corpus[corpus][ALL] = sum(skipped_by_corpus[corpus].values())
        for group in groups:
            part = mine if group == ALL else [r for r in mine if r["group"] == group]
            n = len({r["id"] for r in part})
            if n < TOO_FEW:
                print(f"  {group}: n = {n}, too few to compare")
                continue
            ranked = recommend(part, speed_rounds, *plan.get("speed_wins", SPEED_WINS))
            print(f"\n  {group} (n = {n})")
            for o in ranked:
                mark = ("  <- recommended" if o["recommended"] else "  best score, but slow: speed decided" if o["score_pick"]
                        else "  tied, cheaper alternative" if o["cheaper_alternative"]
                        else "  tied with best" if o["tied_with_best"] else "")
                print(f"    {o['chunking']:9} {o['method']:10} budget {o['budget']:4.0%}  MRR {o['mrr']:.2f}  "
                      f"{o['median_ms']:5.1f} ms  gap to best {o['gap_to_best']:+.2f} [{o['gap_low']:+.2f}, {o['gap_high']:+.2f}]{mark}")
            recommendations += [{"corpus": corpus, "group": group, "n": n, **o} for o in ranked]

    out_dir = new_folder(plan["results"], f"{datetime.now():%Y-%m-%d_%H%M%S}_{plan['folder']}")   # never an earlier run's
    for name, rows in [("summary.csv", summary), ("per_question.csv", per_question), ("speed.csv", speed),
                       ("recommendation.csv", recommendations)]:
        keys = list(dict.fromkeys(k for r in rows for k in r))         # first-seen order: the same every run
        with open(out_dir / name, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
    settings = {"split": split, "corpora": corpora, "chunkings": {c: CHUNKINGS[c] for c in chunkings},
                "chunks": settings_chunks, "overlap_for_size_chunks": OVERLAP, "budget_tokens": budget,
                "budget_tokenizer": gen.name, "embedding_model": MODEL, "model_revision": MODEL_REVISION,
                "bge_query_instruction": QUERY_INSTRUCTION, "bm25": "rank-bm25 BM25Okapi k1=1.5 b=0.75",
                "hybrid": "reciprocal rank fusion of BM25 and bge-small, k=60, equal say", "random_seed": 42,
                "rerank": (f"hybrid's top {rr['candidates']} reordered by {rr['model']} at revision {rr['revision']} "
                           f"(cross-encoder, raw scores, at most {RERANK_MAX_LENGTHS.get(rr['model'], RERANK_MAX_LENGTH)} "
                           "tokens per pair), then the rest of hybrid's list" if "rerank" in methods else "not run"),
                "bootstrap": f"paired, {ROUNDS} rounds, seed 42, middle 95%",
                "speed": f"1 warm-up round discarded, {SPEED_ROUNDS} timed rounds, median per round (rerank: one timed round)",
                "grading_check_corpora": sorted(plan["grading_check"]),
                "recommendation": "best budget score (then MRR, then speed); tied = bootstrap range of the gap to the best holds 0; "
                                  f"speed decides a tie when a tied setup is at least {plan.get('speed_wins', SPEED_WINS)[0]}x faster "
                                  "in every timed round, its slowest round beats the best's fastest, and it saves at least "
                                  f"{plan.get('speed_wins', SPEED_WINS)[1]} ms per question; cheaper alternative = tied and at least 2x faster in every timed round",
                "list_length": LIST_LENGTH, "run_at": datetime.now().strftime("%Y-%m-%d %H:%M")}
    if plan["settings"]:                                               # a config run: say which file and what it set
        c = plan["settings"]["corpus"]
        settings.update(config=str(plan["config"]), documents=c["documents"], questions=c["questions"], methods=methods,
                        ks=ks)
    if plan.get("pooled"):                                             # only when a pooled key was found: used or why not
        settings["pooled_keys"] = plan["pooled"]
    (out_dir / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    write_report(out_dir / "REPORT.md", split, per_question, recommendations, skipped_by_corpus, unread_by_corpus,
                 plan["grading_check"], budget, report_k(ks), confirmations, plan.get("pooled"),
                 plan.get("speed_wins", SPEED_WINS))
    winner = export_winner(plan, recommendations, out_dir) if plan["settings"] else None
    print(f"\nSaved: {shown(out_dir)}  (REPORT.md: the readable summary; summary.csv, per_question.csv, speed.csv, recommendation.csv, settings.json"
          + (", winning_config.toml: the recommended setup as a config file" if winner else "") + ")")
    return out_dir


if __name__ == "__main__":
    main()
