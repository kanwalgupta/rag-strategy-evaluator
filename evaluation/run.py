# One command runs everything on SQuAD and prints a results table (week-2 MVP, DECISIONS 2026-10-17):
#   python -m evaluation.run                  dev questions (the default; used for every decision)
#   python -m evaluation.run --split holdout  holdout questions: run ONCE at the end of a week that tuned settings on dev,
#                                             never to choose anything (not run in week 2: nothing was tuned)
# Chunks every file (up to 500 bge tokens, 10% overlap, cut between words), runs random / BM25 / bge-small for every answerable question,
# grades the ranked lists, prints one table per question group and saves the results under results/ (git-ignored).
import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

from evaluation.chunker import MODEL, MODEL_REVISION, chunk_corpus, load_tokenizer
from evaluation.grader import found_at_k, is_fully_covered, reciprocal_rank
from evaluation.search import LIST_LENGTH, QUERY_INSTRUCTION, BM25Search, EmbeddingSearch, HybridSearch, random_search

ROOT = Path(__file__).resolve().parent.parent
SQUAD = ROOT / "evaluation" / "squad"
QUESTION_FILES = ["questions.jsonl", "questions_handwritten.jsonl", "questions_edgecases.jsonl"]
GROUPS = {"sq": "SQuAD", "hw": "hand-written", "ec": "edge-case"}   # edge cases are kept apart (GRADING_RULES)
KS = [1, 3, 5, 10]
CHUNK_SIZE, OVERLAP = 500, 0.10


def load_questions(split):
    rows = []
    for name in QUESTION_FILES:
        rows += [json.loads(line) for line in open(SQUAD / name, encoding="utf-8")]
    return [r for r in rows if r["split"] == split]


def grade(row, ranked):
    """Every score for one question and one ranked list."""
    out = {f"top{k}": found_at_k(row, ranked, k) for k in KS}
    out["rr"] = reciprocal_rank(row, ranked)
    out["fully10"] = found_at_k(row, ranked, 10, span_test=is_fully_covered)
    out["rank"] = round(1 / out["rr"]) if out["rr"] else None          # 1..10, or None if not in the top 10
    return out


def summarize(results):
    n = len(results)
    s = {"n": n}
    for k in KS:
        s[f"top{k}"] = sum(r[f"top{k}"] for r in results) / n
    s["mrr"] = sum(r["rr"] for r in results) / n
    s["fully10"] = sum(r["fully10"] for r in results) / n
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "holdout"], default="dev")
    args = ap.parse_args()

    questions = load_questions(args.split)
    answerable = [q for q in questions if q["gold"]]
    skipped = len(questions) - len(answerable)                          # unanswerable: not scored for search
    if not answerable:
        raise SystemExit(f"No answerable questions in the {args.split} split: nothing to score.")

    print(f"Chunking {SQUAD / 'docs'} ...")
    tok = load_tokenizer()
    chunks, _ = chunk_corpus(SQUAD / "docs", tok, CHUNK_SIZE, OVERLAP)
    print(f"  {len(chunks)} chunks of up to {CHUNK_SIZE} tokens, {int(OVERLAP * 100)}% overlap")
    print("Loading searches (bge-small embeds all chunks the first time, then reuses them) ...")
    bm25 = BM25Search(chunks)
    bge = EmbeddingSearch(chunks)
    hybrid = HybridSearch(bm25, bge)
    methods = {
        "random": lambda q: random_search(q["id"], chunks),
        "BM25": lambda q: bm25.search(q["question"]),
        "bge-small": lambda q: bge.search(q["question"]),
        "hybrid": lambda q: hybrid.search(q["question"]),
    }

    per_question = []
    for q in answerable:
        for name, search in methods.items():
            ranked = search(q)
            per_question.append({"id": q["id"], "group": GROUPS[q["id"][:2]], "method": name, **grade(q, ranked)})

    # --- print one table per group ---
    summary = []
    print(f"\nResults: {args.split} split, {len(answerable)} answerable questions scored, "
          f"{skipped} unanswerable skipped (graded at the answer step, Nov 3-10).")
    print("Found in top k = share of questions whose answer is in the first k chunks (half rule). "
          "MRR = average of 1/rank. Fully = whole answer inside the top 10.")
    for group in GROUPS.values():
        rows = [r for r in per_question if r["group"] == group]
        if not rows:
            continue
        n = len(rows) // len(methods)
        print(f"\n{group} (n = {n}; one question = {100 / n:.1f} points)")
        print(f"  {'method':10} {'top 1':>6} {'top 3':>6} {'top 5':>6} {'top 10':>7} {'MRR':>6} {'fully':>6}")
        for name in methods:
            s = summarize([r for r in rows if r["method"] == name])
            summary.append({"split": args.split, "group": group, "method": name, **s})
            print(f"  {name:10} {s['top1']:6.0%} {s['top3']:6.0%} {s['top5']:6.0%} {s['top10']:7.0%} {s['mrr']:6.2f} {s['fully10']:6.0%}")

    # --- save ---
    out_dir = ROOT / "results" / f"{datetime.now():%Y-%m-%d_%H%M%S}_{args.split}"
    out_dir.mkdir(parents=True, exist_ok=False)                       # never overwrite an earlier run
    for name, rows in [("summary.csv", summary), ("per_question.csv", per_question)]:
        with open(out_dir / name, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    settings = {"split": args.split, "chunk_size_tokens": CHUNK_SIZE, "overlap": OVERLAP, "chunks": len(chunks),
                "tokenizer_and_embedding_model": MODEL, "model_revision": MODEL_REVISION,
                "bge_query_instruction": QUERY_INSTRUCTION, "bm25": "rank-bm25 BM25Okapi k1=1.5 b=0.75", "hybrid": "reciprocal rank fusion of BM25 and bge-small, k=60, equal say",
                "random_seed": 42, "list_length": LIST_LENGTH, "answerable_scored": len(answerable), "unanswerable_skipped": skipped,
                "run_at": datetime.now().strftime("%Y-%m-%d %H:%M")}
    (out_dir / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    print(f"\nSaved: {out_dir.relative_to(ROOT)}  (summary.csv, per_question.csv, settings.json)")


if __name__ == "__main__":
    main()
