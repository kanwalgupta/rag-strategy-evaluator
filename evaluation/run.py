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
import statistics
import time
from datetime import datetime
from pathlib import Path

from evaluation.chunker import MODEL, MODEL_REVISION, chunk_corpus, load_tokenizer
from evaluation.grader import (answer_location, found_at_k, found_within_budget, is_fully_covered, is_touched,
                               reciprocal_rank, share_at_k)
from evaluation.parse import parse
from evaluation.search import LIST_LENGTH, QUERY_INSTRUCTION, BM25Search, EmbeddingSearch, HybridSearch, random_search
from evaluation.tokens import GeneratorTokens

ROOT = Path(__file__).resolve().parent.parent
SQUAD = ROOT / "evaluation" / "squad"
FASTAPI = ROOT / "evaluation" / "fastapi"
QUESTION_FILES = ["questions.jsonl", "questions_handwritten.jsonl", "questions_edgecases.jsonl"]
CORPORA = {"squad": (SQUAD, QUESTION_FILES), "fastapi": (FASTAPI, ["questions.jsonl"])}
GROUPS = {"sq": "SQuAD", "hw": "hand-written", "ec": "edge-case", "fa": "FastAPI"}   # edge cases are kept apart
SPLIT_BY_SOURCE = {"fa"}                              # one file, two writers: Kanwal's and LLM-written questions compared
CHUNKINGS = {"size-500": ("size", 500), "size-200": ("size", 200), "structure": ("structure", 500)}
METHODS = ["random", "BM25", "bge-small", "hybrid"]
KS = [1, 3, 5, 10]
OVERLAP = 0.10
BUDGET = 2000                                         # tokens the generator reads (GRADING_RULES section 6)
TOO_FEW = 5                                           # groups smaller than this are shown as "too few to compare"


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


def group_of(q):
    """The results group of a question: its file (id prefix), and for FastAPI also who wrote it."""
    prefix = q["id"][:2]
    return f"{GROUPS[prefix]} {q['source']}" if prefix in SPLIT_BY_SOURCE else GROUPS[prefix]


def make_slices(rows):
    """The slices a table is printed for: every group, then every where / kind / tag value when there is more than one.
    A question has one kind but zero or more tags, so a question with two tags appears in both tag slices."""
    slices = [("group", g) for g in sorted({r["group"] for r in rows})]
    for label in ("where", "kind"):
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
            s.update(vs_bm25_better=better, vs_bm25_worse=worse, vs_bm25_p=sign_test(better, worse))
            vs = f"   vs BM25: better {better}, worse {worse}, p = {s['vs_bm25_p']:.2f}"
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
    per_question, summary, speed, settings_chunks = [], [], [], {}
    print(f"Results: {args.split} split. Found in top k = answer in the first k chunks (half rule); MRR = average 1/rank;"
          f" fully / touched = every needed piece fully / at least partly in the top 10; pieces = average share of needed"
          f" pieces found in the top 10 (partial credit for list and multi-part answers); budget = found within the first {BUDGET} {gen.name}"
          " tokens of results (fair across chunk sizes). Unanswerable questions are skipped (graded at the answer step).")
    for corpus in corpora:
        questions = work[corpus]
        answerable = [q for q in questions if q["gold"]]
        if not answerable:
            print(f"\n=== {corpus}: no answerable {args.split} questions yet, skipped")
            continue
        folder = CORPORA[corpus][0] / "docs"
        texts = {p.name: open(p, encoding="utf-8", newline="").read() for p in sorted(folder.glob("*")) if p.suffix in (".txt", ".md")}
        elements = {name: parse(name, text) for name, text in texts.items()}
        where = {q["id"]: answer_location(q, elements) for q in answerable}
        for chunking in chunkings:
            method, size = CHUNKINGS[chunking]
            chunks, _ = chunk_corpus(folder, tok, size, OVERLAP, method=method)
            settings_chunks[f"{corpus}/{chunking}"] = len(chunks)
            bm25 = BM25Search(chunks)
            bge = EmbeddingSearch(chunks)
            searches = {"random": lambda q: random_search(q["id"], chunks), "BM25": lambda q: bm25.search(q["question"]),
                        "bge-small": lambda q: bge.search(q["question"]),
                        "hybrid": HybridSearch(bm25, bge).search}
            rows, times = [], {m: [] for m in METHODS}
            for q in answerable:
                for m in METHODS:
                    arg = q if m in ("random", "BM25", "bge-small") else q["question"]
                    t0 = time.perf_counter()
                    ranked = searches[m](arg)
                    times[m].append(1000 * (time.perf_counter() - t0))
                    rows.append({"corpus": corpus, "chunking": chunking, "id": q["id"], "group": group_of(q),
                                 "kind": q.get("kind", ""), "tags": ";".join(q.get("tags") or []),
                                 "where": where[q["id"]], "method": m,
                                 "ms": round(times[m][-1], 2), **grade(q, ranked, gen)})
            per_question += rows
            skipped = ", ".join(f"{k} {v}" for k, v in sorted(unanswerable_counts(questions).items()))
            print(f"\n=== {corpus} / {chunking}: {len(chunks)} chunks, {len(answerable)} answerable questions, "
                  f"{len(questions) - len(answerable)} unanswerable skipped" + (f" ({skipped})" if skipped else ""))
            for label, value in make_slices(rows):
                part = [r for r in rows if in_slice(r, label, value)]
                if part:
                    for s in print_table(f"{label} = {value}", part):
                        summary.append({"corpus": corpus, "chunking": chunking, **s})
            line = ", ".join(f"{m} {statistics.median(t):.1f} ms (p99 {sorted(t)[max(0, math.ceil(0.99 * len(t)) - 1)]:.1f})"
                             for m, t in times.items())
            print(f"  search time per question, median (p99): {line}; cost $0 (all local)")
            speed += [{"corpus": corpus, "chunking": chunking, "method": m, "median_ms": statistics.median(t),
                       "p99_ms": sorted(t)[max(0, math.ceil(0.99 * len(t)) - 1)]} for m, t in times.items()]

    out_dir = ROOT / "results" / f"{datetime.now():%Y-%m-%d_%H%M%S}_{args.split}"
    out_dir.mkdir(parents=True, exist_ok=False)                       # never overwrite an earlier run
    for name, rows in [("summary.csv", summary), ("per_question.csv", per_question), ("speed.csv", speed)]:
        keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
        with open(out_dir / name, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
    settings = {"split": args.split, "corpora": corpora, "chunkings": {c: CHUNKINGS[c] for c in chunkings},
                "chunks": settings_chunks, "overlap_for_size_chunks": OVERLAP, "budget_tokens": BUDGET,
                "budget_tokenizer": gen.name, "embedding_model": MODEL, "model_revision": MODEL_REVISION,
                "bge_query_instruction": QUERY_INSTRUCTION, "bm25": "rank-bm25 BM25Okapi k1=1.5 b=0.75",
                "hybrid": "reciprocal rank fusion of BM25 and bge-small, k=60, equal say", "random_seed": 42,
                "list_length": LIST_LENGTH, "run_at": datetime.now().strftime("%Y-%m-%d %H:%M")}
    (out_dir / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    print(f"\nSaved: {out_dir.relative_to(ROOT)}  (summary.csv, per_question.csv, speed.csv, settings.json)")


if __name__ == "__main__":
    main()
