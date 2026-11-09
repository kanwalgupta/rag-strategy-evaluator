# One command runs every strategy on every corpus and prints the results tables (DECISIONS 2026-10-24, week-3 plan):
#   python -m evaluation.run                        dev questions, all corpora, all chunkings (the default)
#   python -m evaluation.run --corpus squad --chunking size-500     a quicker partial run
#   python -m evaluation.run --split holdout        holdout: once, at the end of a week that tuned settings on dev
# For each corpus that has answerable questions and each chunking (500 tokens, 200 tokens, structure), it runs random /
# BM25 / bge-small / hybrid, grades every ranked list, and prints tables split by group, by where the answer sits, by
# question kind and by tag, with each method compared to BM25 question by question, and search speed. Results go to results/.
import argparse
import csv
import json
import math
import random
import statistics
import time
from datetime import datetime
from pathlib import Path

from evaluation.chunker import MODEL, MODEL_REVISION, chunk_corpus, load_tokenizer
from evaluation.grader import (answer_location, found_at_k, found_within_budget, is_fully_covered, is_touched,
                               reciprocal_rank, share_at_k)
from evaluation.parse import READABLE, parse, unreadable
from evaluation.search import LIST_LENGTH, QUERY_INSTRUCTION, BM25Search, EmbeddingSearch, HybridSearch, random_search
from evaluation.tokens import GeneratorTokens

ROOT = Path(__file__).resolve().parent.parent
SQUAD = ROOT / "evaluation" / "squad"
FASTAPI = ROOT / "evaluation" / "fastapi"
QUESTION_FILES = ["questions.jsonl", "questions_handwritten.jsonl", "questions_edgecases.jsonl"]
CORPORA = {"squad": (SQUAD, QUESTION_FILES), "fastapi": (FASTAPI, ["questions.jsonl"]),
           "fastapi-written": (FASTAPI, ["generated/questions_full.jsonl"])}   # the question writer's set, same documents
GROUPS = {"sq": "SQuAD", "hw": "hand-written", "ec": "edge-case", "fa": "FastAPI", "qw": "tool-written"}   # edge cases are kept apart
SPLIT_BY_SOURCE = {"fa"}                              # one file, two writers: Kanwal's and LLM-written questions compared
CHUNKINGS = {"size-500": ("size", 500), "size-200": ("size", 200), "structure": ("structure", 500)}
METHODS = ["random", "BM25", "bge-small", "hybrid"]
KS = [1, 3, 5, 10]
OVERLAP = 0.10
BUDGET = 2000                                         # tokens the generator reads (GRADING_RULES section 6)
TOO_FEW = 5                                           # groups smaller than this are shown as "too few to compare"
SPEED_ROUNDS = 5                                      # timed rounds after one discarded warm-up (Marina, PR #3)
GRADING_CHECK = {"squad"}                             # proves the grading, never picks a strategy (Marina, PR #3)


def load_questions(split, corpus="squad"):
    folder, files = CORPORA[corpus]
    rows = []
    for name in files:
        path = folder / name
        if path.exists():
            rows += [json.loads(line) for line in open(path, encoding="utf-8")]
    return [r for r in rows if r["split"] == split]


def grade(row, ranked, tokens=None):
    """Every score for one question and one ranked list."""
    out = {f"top{k}": found_at_k(row, ranked, k) for k in KS}
    out["rr"] = reciprocal_rank(row, ranked)
    out["fully10"] = found_at_k(row, ranked, 10, span_test=is_fully_covered)
    out["touched10"] = found_at_k(row, ranked, 10, span_test=is_touched)
    out["pieces10"] = share_at_k(row, ranked, 10)                    # share of needed pieces in the top 10
    if tokens is not None:
        out["budget"] = found_within_budget(row, ranked, BUDGET, tokens.count, tokens.keep_end)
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


def unanswerable_counts(questions):
    """Unanswerable questions per group and per tag: they have no answer location, so they are counted, not scored."""
    counts = {}
    for q in questions:
        if not q["gold"]:
            for key in [group_of(q)] + [f"tag {t}" for t in q.get("tags") or []]:
                counts[key] = counts.get(key, 0) + 1
    return counts


CHUNKING_NAMES = {"size-500": "500-token chunks", "size-200": "200-token chunks", "structure": "structure chunks"}
METHOD_NAMES = {"BM25": "keyword (BM25)", "bge-small": "meaning (bge-small)", "hybrid": "hybrid (keyword + meaning)"}
HOW_TO_READ = """## How to read this

Each question has its answer marked in the documents. A search method returns a ranked list of text chunks; the
question counts as **found** when the returned text holds at least half of the marked answer.

- **Found within budget** (the main score): the share of questions whose answer is inside the first {budget} tokens of
  search results, about what an AI answer-writer would read. Every chunking gets the same amount of text, so big and
  small chunks are compared fairly.
- **Top 5**: the share of questions whose answer is in the first 5 chunks.
- **MRR**: how high the answer sits on average: 1.00 = always first, 0.50 = second on average, 0 = never in the top 10.
- **Gap to best [range]**: how far behind the best setup, in the main score. The range is where the gap would
  likely fall with a different set of similar questions (95% paired bootstrap). A range that includes 0 means the
  gap could be luck: **not clearly worse**. That is not the same as "as good".
- **Won / lost**: questions this setup found within the budget and the best didn't, and the other way round.
- **Recommended**: the setup with the best main score (then higher MRR, then faster).
- **Speed**: the median search time across {rounds} timed rounds after a discarded warm-up round, with the fastest and
  slowest round in brackets.
- **Cheaper alternative**: a setup not clearly worse than the recommended one and at least twice as fast in every
  round. Information only. Search speeds here are a few to ~30 ms, small next to an AI writing an answer (seconds).
  All methods run locally, cost $0.
- **Where the answer sits**: the document element holding the marked answer (text, code, list, table, box);
  **mixed** = an answer whose pieces sit in different element types, e.g. a sentence and a code block.

Top 5 and MRR count chunks, not text, so they favour big chunks (5 big chunks hold more text than 5 small ones);
that is why the main score is the budget. Unanswerable questions (no answer in the documents) are not scored here;
they are graded when answers are written. Groups are small, so results are directional, not proof.
"""


def grading_check_section(title, rows):
    """A corpus that only proves the grading works: its scores per group, with no recommendation or verdict."""
    lines = ["", f"## {title}: grading check, not used to pick a strategy", "",
             "These rows show the grading behaves as expected and how the person who wrote a question changes the scores; the "
             "strategy comparison comes from the other corpus.", "",
             "| Questions | Chunking | Search | Found within budget | Top 5 | MRR |", "|---|---|---|---|---|---|"]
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
                         f"{statistics.mean(float(r['top5']) for r in sel):.0%} | "
                         f"{statistics.mean(r['rr'] for r in sel):.2f} |")
    return lines


def write_report(path, split, per_question, recommendations, skipped_by_corpus, unread_by_corpus=None):
    """A short, plain-language results page (REPORT.md): one section per question group with the recommendation, all
    setups ranked, and where the recommended setup struggles. The numbers come from the same rows as the CSV files."""
    corpus_names = {"squad": "SQuAD", "fastapi": "FastAPI docs"}
    lines = [f"# Retrieval results ({split} questions, {datetime.now():%Y-%m-%d %H:%M})", "",
             HOW_TO_READ.format(budget=BUDGET, rounds=SPEED_ROUNDS)]
    for corpus, unread in (unread_by_corpus or {}).items():
        if unread:
            lines += ["", f"**Not read: {corpus_names.get(corpus, corpus)} has files no parser reads yet ("
                      + ", ".join(f"{n} x {ext}" for ext, n in unread.items()) + "); they are not part of these results.**"]
    for corpus in dict.fromkeys(r["corpus"] for r in per_question):
        if corpus in GRADING_CHECK:
            lines += grading_check_section(corpus_names.get(corpus, corpus),
                                           [r for r in per_question if r["corpus"] == corpus])
            continue
        for group in dict.fromkeys(r["group"] for r in recommendations if r["corpus"] == corpus):
            recs = [r for r in recommendations if r["corpus"] == corpus and r["group"] == group]
            rows = [r for r in per_question if r["corpus"] == corpus and r["group"] == group]
            best, = [r for r in recs if r["recommended"]]
            tied = [r for r in recs if r["tied_with_best"] and not r["recommended"]]
            cheaper = [r for r in recs if r["cheaper_alternative"]]
            worse = [r for r in recs if not r["tied_with_best"]]
            name = lambda r: f"{CHUNKING_NAMES[r['chunking']]} + {METHOD_NAMES[r['method']]}"
            skipped = skipped_by_corpus.get(corpus, {}).get(group, 0)
            title = corpus_names.get(corpus, corpus)
            label = "dataset" if group == title else group.removeprefix("FastAPI ").strip()
            lines += ["", f"## {title}: {label} questions "
                          f"({best['n']} answerable{f', {skipped} unanswerable not scored' if skipped else ''}; "
                          f"one question = {100 / best['n']:.1f} points)", "",
                      f"**Recommended: {name(best)}.** Found within budget for {best['budget']:.0%} of questions, "
                      f"MRR {best['mrr']:.2f}, {best['median_ms']:.0f} ms per question. "
                      f"{len(tied)} other setup{'s' if len(tied) != 1 else ''} not clearly worse "
                      f"(can't be told apart from it on these questions); {len(worse)} clearly worse."
                      + ("".join(f" Cheaper alternative: {name(r)}, {r['budget']:.0%} "
                                 f"({100 * r['gap_to_best']:.0f} points behind), "
                                 f"{r['times_faster']:.0f}x faster or more in every round; not clearly worse here, "
                                 f"not proven as good." for r in cheaper[:2]) if cheaper else ""), "",
                      "| Chunking | Search | Found within budget | Top 5 | MRR | Speed | Won / lost vs best | "
                      "Gap to best [range] | Verdict |",
                      "|---|---|---|---|---|---|---|---|---|"]
            found = {(x["id"], x["chunking"], x["method"]): float(x["budget"]) for x in rows}
            ids = sorted({x["id"] for x in rows})
            for r in recs:
                mine = [x for x in rows if (x["chunking"], x["method"]) == (r["chunking"], r["method"])]
                top5 = statistics.mean(float(x["top5"]) for x in mine)
                me, top = (r["chunking"], r["method"]), (best["chunking"], best["method"])
                won = sum(found[(i, *me)] > found[(i, *top)] for i in ids)
                lost = sum(found[(i, *me)] < found[(i, *top)] for i in ids)
                verdict = ("**recommended**" if r["recommended"] else "not clearly worse, cheaper" if r["cheaper_alternative"]
                           else "not clearly worse" if r["tied_with_best"] else "worse")
                lines.append(f"| {CHUNKING_NAMES[r['chunking']]} | {METHOD_NAMES[r['method']]} | {r['budget']:.0%} | "
                             f"{top5:.0%} | {r['mrr']:.2f} | {r['median_ms']:.0f} ms ({r['ms_low']:.0f}-{r['ms_high']:.0f}) | "
                             f"{'-' if r['recommended'] else f'{won} / {lost}'} | "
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
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def summarize(results):
    n = len(results)
    s = {"n": n}
    for key in [f"top{k}" for k in KS] + ["fully10", "touched10", "pieces10", "budget"]:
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


def recommend(rows, speed_rounds):
    """Pick the configuration (chunking + method) for one group of questions (DECISIONS 2026-10-24):
    1. main score = found within the text budget (the same amount of text from every chunking: fair);
    2. recommend the best one: highest budget score, then higher MRR, then faster (DECISIONS 2026-10-24, revised:
       the first rule, "fastest of those tied with the best", recommended a setup 14 points worse to save 3 ms);
    3. every setup whose gap to the best could be luck (paired bootstrap range holds 0) is "tied with the best", and
       a tied setup at least twice as fast as the best in every timed round is listed as a cheaper alternative:
       information, not the winner ("not significantly worse" is not "as good"; speed gaps of a few ms are noise next
       to an AI answer).
    rows = per-question results of one group (all chunkings and methods); speed_rounds[(chunking, method)] = median ms
    per timed round, in round order, so two setups are compared within the same round.
    Random order is a ruler check, never a candidate. Returns a list of dicts, best score first."""
    configs = sorted({(r["chunking"], r["method"]) for r in rows if r["method"] != "random"})
    speed_ms = {c: statistics.median(speed_rounds[c]) for c in configs}
    score = {c: {r["id"]: float(r["budget"]) for r in rows if (r["chunking"], r["method"]) == c} for c in configs}
    mrr = {c: statistics.mean(r["rr"] for r in rows if (r["chunking"], r["method"]) == c) for c in configs}
    mean = {c: statistics.mean(score[c].values()) for c in configs}
    best = max(configs, key=lambda c: (mean[c], mrr[c], -speed_ms[c]))
    ids = sorted(score[best])
    out = []
    for c in sorted(configs, key=lambda c: (-mean[c], -mrr[c], speed_ms[c])):
        gap, low, high = paired_bootstrap([score[best][i] for i in ids], [score[c][i] for i in ids])
        ratio = min(b / max(m, 0.1) for b, m in zip(speed_rounds[best], speed_rounds[c], strict=True))
        out.append({"chunking": c[0], "method": c[1], "budget": mean[c], "mrr": mrr[c], "median_ms": speed_ms[c],
                    "ms_low": min(speed_rounds[c]), "ms_high": max(speed_rounds[c]), "times_faster": ratio,
                    "gap_to_best": gap, "gap_low": low, "gap_high": high, "tied_with_best": c == best or low <= 0})
    for o in out:
        o["recommended"] = (o["chunking"], o["method"]) == best
        o["cheaper_alternative"] = (o["tied_with_best"] and not o["recommended"] and o["times_faster"] >= 2)
    return out


def print_table(title, rows):
    """One table: a line per method, for one slice of questions (rows = per-question results)."""
    n = len({r["id"] for r in rows})
    if n < TOO_FEW:
        print(f"  {title}: n = {n}, too few to compare")
        return []
    print(f"\n  {title} (n = {n}; one question = {100 / n:.1f} points)")
    print(f"    {'method':10} {'top 1':>6} {'top 3':>6} {'top 5':>6} {'top 10':>7} {'MRR':>6} {'fully':>6} {'touched':>8} {'pieces':>7} {'budget':>7}")
    out, base = [], {r["id"]: r["rr"] for r in rows if r["method"] == "BM25"}
    for m in METHODS:
        mine = [r for r in rows if r["method"] == m]
        if not mine:
            continue
        s = summarize(mine)
        vs = ""
        if m != "BM25" and base:
            better = sum(r["rr"] > base[r["id"]] for r in mine)
            worse = sum(r["rr"] < base[r["id"]] for r in mine)
            gap, low, high = paired_bootstrap([r["rr"] for r in mine], [base[r["id"]] for r in mine])
            s.update(vs_bm25_better=better, vs_bm25_worse=worse, vs_bm25_p=sign_test(better, worse),
                     vs_bm25_mrr_gap=gap, vs_bm25_mrr_low=low, vs_bm25_mrr_high=high)
            vs = (f"   vs BM25: better {better}, worse {worse}, p = {s['vs_bm25_p']:.2f}; "
                  f"MRR {gap:+.2f} [{low:+.2f}, {high:+.2f}]")
        print(f"    {m:10} {s['top1']:6.0%} {s['top3']:6.0%} {s['top5']:6.0%} {s['top10']:7.0%} {s['mrr']:6.2f} "
              f"{s['fully10']:6.0%} {s['touched10']:8.0%} {s['pieces10']:7.0%} {s.get('budget', 0):7.0%}{vs}")
        out.append({"slice": title, "method": m, **s})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "holdout"], default="dev")
    ap.add_argument("--corpus", choices=["all"] + list(CORPORA), default="all")
    ap.add_argument("--chunking", choices=["all"] + list(CHUNKINGS), default="all")
    args = ap.parse_args()

    corpora = list(CORPORA) if args.corpus == "all" else [args.corpus]
    chunkings = list(CHUNKINGS) if args.chunking == "all" else [args.chunking]
    work = {c: load_questions(args.split, c) for c in corpora}
    if not any(q["gold"] for qs in work.values() for q in qs):
        raise SystemExit(f"No answerable questions in the {args.split} split: nothing to score.")

    tok, gen = load_tokenizer(), GeneratorTokens()
    per_question, summary, speed, settings_chunks, recommendations, skipped_by_corpus = [], [], [], {}, [], {}
    unread_by_corpus = {}
    print(f"Results: {args.split} split. Found in top k = answer in the first k chunks (half rule); MRR = average 1/rank;"
          f" fully / touched = every needed piece fully / at least partly in the top 10; pieces = average share of needed"
          f" pieces found in the top 10 (partial credit for list and multi-part answers); budget = found within the first {BUDGET} {gen.name}"
          " tokens of results (fair across chunk sizes). Unanswerable questions are skipped (graded at the answer step).")
    for corpus in corpora:
        questions = work[corpus]
        answerable = [q for q in questions if q["gold"]]
        if not answerable:
            folder, files = CORPORA[corpus]
            missing = [f for f in files if not (folder / f).exists()]
            why = f"question file not found: {', '.join(missing)}" if missing else f"no answerable {args.split} questions yet"
            print(f"\n=== {corpus}: {why}, skipped")
            continue
        folder = CORPORA[corpus][0] / "docs"
        texts = {p.name: open(p, encoding="utf-8", newline="").read() for p in sorted(folder.glob("*")) if p.suffix.lower() in READABLE}
        elements = {name: parse(name, text) for name, text in texts.items()}
        where = {q["id"]: answer_location(q, elements) for q in answerable}
        skipped_by_corpus[corpus] = {k: v for k, v in unanswerable_counts(questions).items() if not k.startswith("tag ")}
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
            bge = EmbeddingSearch(chunks)
            searches = {"random": lambda q: random_search(q["id"], chunks), "BM25": lambda q: bm25.search(q["question"]),
                        "bge-small": lambda q: bge.search(q["question"]),
                        "hybrid": HybridSearch(bm25, bge).search}
            inputs = {m: [q if m in ("random", "BM25", "bge-small") else q["question"] for q in answerable] for m in METHODS}
            times = time_searches(searches, inputs)
            rows = []
            for i, q in enumerate(answerable):
                for m in METHODS:
                    ranked = searches[m](inputs[m][i])
                    rows.append({"corpus": corpus, "chunking": chunking, "id": q["id"], "group": group_of(q),
                                 "kind": q.get("kind", ""), "tags": ";".join(q.get("tags") or []),
                                 "shape": answer_shape(q), "where": where[q["id"]], "method": m,
                                 "ms": round(statistics.median(r[i] for r in times[m]), 2), **grade(q, ranked, gen)})
            per_question += rows
            skipped = ", ".join(f"{k} {v}" for k, v in sorted(unanswerable_counts(questions).items()))
            print(f"\n=== {corpus} / {chunking}: {len(chunks)} chunks, {len(answerable)} answerable questions, "
                  f"{len(questions) - len(answerable)} unanswerable skipped" + (f" ({skipped})" if skipped else ""))
            for label, value in make_slices(rows):
                part = [r for r in rows if in_slice(r, label, value)]
                if part:
                    for s in print_table(f"{label} = {value}", part):
                        summary.append({"corpus": corpus, "chunking": chunking, **s})
            per_round = {m: [statistics.median(r) for r in rounds] for m, rounds in times.items()}
            pooled = {m: sorted(x for r in rounds for x in r) for m, rounds in times.items()}
            line = ", ".join(f"{m} {statistics.median(per_round[m]):.1f} ms (p99 {t[max(0, math.ceil(0.99 * len(t)) - 1)]:.1f})"
                             for m, t in pooled.items())
            print(f"  search time per question, median over {SPEED_ROUNDS} rounds (p99): {line}; cost $0 (all local)")
            speed += [{"corpus": corpus, "chunking": chunking, "method": m, "median_ms": statistics.median(per_round[m]),
                       "fastest_round_ms": min(per_round[m]), "slowest_round_ms": max(per_round[m]),
                       "p99_ms": t[max(0, math.ceil(0.99 * len(t)) - 1)], "rounds": SPEED_ROUNDS}
                      for m, t in pooled.items()]
            speed_rounds.update({(chunking, m): v for m, v in per_round.items()})

        # recommendation per group, across every chunking x method (DECISIONS 2026-10-24)
        if corpus in GRADING_CHECK:
            print(f"\n=== {corpus}: grading check, no recommendation (the strategy comparison comes from FastAPI)")
            continue
        mine = [r for r in per_question if r["corpus"] == corpus]
        print(f"\n=== {corpus}: recommendation per group (main score = found within the {BUDGET}-token budget; "
              f"[range] = 95% bootstrap range of the gap to the best; best score wins; tied = the gap could be luck)")
        for group in sorted({r["group"] for r in mine}):
            part = [r for r in mine if r["group"] == group]
            n = len({r["id"] for r in part})
            if n < TOO_FEW:
                print(f"  {group}: n = {n}, too few to compare")
                continue
            ranked = recommend(part, speed_rounds)
            print(f"\n  {group} (n = {n})")
            for o in ranked:
                mark = ("  <- recommended" if o["recommended"] else "  tied, cheaper alternative" if o["cheaper_alternative"]
                        else "  tied with best" if o["tied_with_best"] else "")
                print(f"    {o['chunking']:9} {o['method']:10} budget {o['budget']:4.0%}  MRR {o['mrr']:.2f}  "
                      f"{o['median_ms']:5.1f} ms  gap to best {o['gap_to_best']:+.2f} [{o['gap_low']:+.2f}, {o['gap_high']:+.2f}]{mark}")
            recommendations += [{"corpus": corpus, "group": group, "n": n, **o} for o in ranked]

    out_dir = ROOT / "results" / f"{datetime.now():%Y-%m-%d_%H%M%S}_{args.split}"
    out_dir.mkdir(parents=True, exist_ok=False)                       # never overwrite an earlier run
    for name, rows in [("summary.csv", summary), ("per_question.csv", per_question), ("speed.csv", speed),
                       ("recommendation.csv", recommendations)]:
        keys = list(dict.fromkeys(k for r in rows for k in r))         # first-seen order: the same every run
        with open(out_dir / name, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
    settings = {"split": args.split, "corpora": corpora, "chunkings": {c: CHUNKINGS[c] for c in chunkings},
                "chunks": settings_chunks, "overlap_for_size_chunks": OVERLAP, "budget_tokens": BUDGET,
                "budget_tokenizer": gen.name, "embedding_model": MODEL, "model_revision": MODEL_REVISION,
                "bge_query_instruction": QUERY_INSTRUCTION, "bm25": "rank-bm25 BM25Okapi k1=1.5 b=0.75",
                "hybrid": "reciprocal rank fusion of BM25 and bge-small, k=60, equal say", "random_seed": 42,
                "bootstrap": f"paired, {ROUNDS} rounds, seed 42, middle 95%",
                "speed": f"1 warm-up round discarded, {SPEED_ROUNDS} timed rounds, median per round",
                "grading_check_corpora": sorted(GRADING_CHECK),
                "recommendation": "best budget score (then MRR, then speed); tied = bootstrap range of the gap to the best holds 0; cheaper alternative = tied and at least 2x faster in every timed round",
                "list_length": LIST_LENGTH, "run_at": datetime.now().strftime("%Y-%m-%d %H:%M")}
    (out_dir / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    write_report(out_dir / "REPORT.md", args.split, per_question, recommendations, skipped_by_corpus, unread_by_corpus)
    print(f"\nSaved: {out_dir.relative_to(ROOT)}  (REPORT.md: the readable summary; summary.csv, per_question.csv, speed.csv, recommendation.csv, settings.json)")


if __name__ == "__main__":
    main()
