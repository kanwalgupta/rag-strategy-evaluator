# Does BM25 beat bge-small mainly on questions that hinge on a rare word? (DECISIONS 2026-10-21)
# For each answerable dev question: its rarest word = the question word found in the fewest chunks (words found in
# no chunk can't help BM25 and are skipped). "Rare" = that word is in at most RARE chunks. Then count, per group,
# where BM25 or bge-small ranked the answer higher, using the latest results/ run (python -m evaluation.run first).
import csv
import glob
import sys

from evaluation.chunker import chunk_corpus, load_tokenizer
from evaluation.run import GROUPS, SQUAD, load_questions
from evaluation.search import words

RARE = 2                                              # in at most 2 of the 457 chunks


def main():
    runs = sorted(glob.glob("results/*_dev"))
    if not runs:
        sys.exit("No dev results yet: run  python -m evaluation.run  first.")
    rr = {(r["id"], r["method"]): float(r["rr"]) for r in csv.DictReader(open(runs[-1] + "/per_question.csv", encoding="utf-8"))}

    chunks, _ = chunk_corpus(SQUAD / "docs", load_tokenizer())
    chunk_words = [set(words(c["text"])) for c in chunks]
    in_chunks = lambda w: sum(w in cw for cw in chunk_words)

    print(f"Results from {runs[-1]}. Rare = the question's rarest word is in at most {RARE} of {len(chunks)} chunks.\n")
    for prefix in ("sq", "hw"):
        table = {"rare": [0, 0, 0], "common": [0, 0, 0]}  # BM25 better, bge better, tie
        examples = []
        for q in load_questions("dev"):
            if not q["gold"] or not q["id"].startswith(prefix):
                continue
            counts = {w: in_chunks(w) for w in set(words(q["question"]))}
            counts = {w: n for w, n in counts.items() if n > 0}
            word, n = min(counts.items(), key=lambda kv: (kv[1], kv[0]))
            group = "rare" if n <= RARE else "common"
            b, e = rr[(q["id"], "BM25")], rr[(q["id"], "bge-small")]
            table[group][0 if b > e else 1 if e > b else 2] += 1
            if group == "rare":
                examples.append(f"{q['id']} '{word}' in {n} chunk(s)")
        print(GROUPS[prefix])
        for group, (bw, ew, t) in table.items():
            print(f"  {group:6} questions: {bw + ew + t:2}  BM25 better {bw:2}  bge better {ew:2}  ties {t:2}")
        print("  rare-word questions:", "; ".join(examples) or "none", "\n")


if __name__ == "__main__":
    main()
