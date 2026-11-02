# Check every test-set row against the rules in GRADING_RULES.md (sections 1 and 8). Exits with an error if any row breaks a rule.
import json, os, string, sys
from collections import Counter

if __package__ in (None, ""):                         # run as a script: make `evaluation` importable
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from evaluation.splits import fastapi_splits

CORPUS_DOCS = {"squad": "evaluation/squad/docs", "fastapi": "evaluation/fastapi/docs"}
FILES = {"evaluation/squad/questions.jsonl": ("sq-", "squad"),
         "evaluation/squad/questions_handwritten.jsonl": ("hw-", "squad"),
         "evaluation/squad/questions_edgecases.jsonl": ("ec-", "squad"),
         "evaluation/fastapi/questions.jsonl": ("fa-", "fastapi")}          # checked once it exists
FIELDS = {"id", "question", "type", "source", "split", "gold", "gold_mode", "reference_answer", "expected_answer", "tags",
          "note", "kind", "evidence", "question_as_typed", "persona"}
KINDS = {"fact", "exact term", "how-to", "why", "yes/no", "list", "comparison", "chained"}   # DECISIONS 2026-10-21
TYPES = {"lookup", "unanswerable"}
SOURCES = {"squad_v2", "hand-written", "llm-written", "ragas-written"}
TAGS = {"partly-answerable", "false-premise", "conflicting", "exclusion", "chronology", "paraphrase"}
SENTENCE_MARKS = ".,;:!?"


def bad_ending(s):
    # Rule 8.3: no trailing space or punctuation, except a closing mark whose opening one is inside the text: brackets,
    # braces and quotes, and in Markdown a closing backtick, * or _ (emphasis) or the > of an HTML tag; and a % after a digit.
    if s != s.strip():
        return True
    pairs = {")": "(", "]": "[", '"': '"', "'": "'", "”": "“", "’": "‘", "}": "{", "`": "`", "*": "*", "_": "_", ">": "<"}
    if s[-1] in pairs:
        return pairs[s[-1]] not in s[:-1]
    if s[-1] == "%" and len(s) > 1 and s[-2].isdigit():
        return False
    return s[-1] in string.punctuation


def bad_start(s):
    # Rule 8.3, the start: no leading space and no leading sentence punctuation (, . ; : ! ?). Markdown and code marks
    # that belong to the text may open it (# heading, @decorator, $ prompt, `code`, *emphasis*, quotes, brackets), and so
    # may an ellipsis the document itself opens a sentence with ("...and see how").
    if s != s.strip():
        return True
    return s[0] in SENTENCE_MARKS and not s.startswith("...")


def main():
    sys.stdout.reconfigure(encoding="utf-8")          # the FastAPI pages contain emoji
    # Read files without line-ending translation, so a stray "\r" is caught instead of hidden.
    corpus_texts = {c: {name: open(f"{d}/{name}", encoding="utf-8", newline="").read() for name in os.listdir(d)}
                    for c, d in CORPUS_DOCS.items()}

    problems, rows = [], []
    # Every corpus file must use plain "\n" line endings, including files no answer points to (the search reads them all).
    for c, texts in corpus_texts.items():
        for name, text in texts.items():
            if "\r" in text:
                problems.append(f"{CORPUS_DOCS[c]}/{name}: contains \\r")

    for path, (prefix, corpus) in FILES.items():
        if not os.path.exists(path):
            continue
        texts = corpus_texts[corpus]
        file_rows = []
        for line_no, line in enumerate(open(path, encoding="utf-8"), 1):
            r = json.loads(line)
            rows.append(r)
            file_rows.append(r)
            where = f"{path}:{line_no} {r.get('id')}"
            def bad(msg):
                problems.append(f"{where}: {msg}")

            if set(r) - FIELDS:
                bad(f"unknown fields {sorted(set(r) - FIELDS)}")
            # expected_answer = what a correct written reply says (judged at the answer step); reference_answer = the marked text
            if not isinstance(r.get("expected_answer"), str) or not r["expected_answer"].strip():
                bad("expected_answer is missing or empty")
            if not r["id"].startswith(prefix):
                bad(f"id should start with {prefix}")
            if r["type"] not in TYPES or r["source"] not in SOURCES:
                bad("type or source not allowed")
            if r.get("split") not in ("dev", "holdout"):   # tuning uses dev only; holdout scored once per tuning week
                bad("split must be 'dev' or 'holdout'")
            if "kind" in r and r["kind"] not in KINDS:
                bad(f"unknown kind {r['kind']!r}")
            if not set(r.get("tags", [])) <= TAGS:
                bad(f"unknown tags {r.get('tags')}")
            if not ((r["type"] == "unanswerable") == (r["gold"] == []) == (r["reference_answer"] == "NOT IN CORPUS")):
                bad("type, gold and reference_answer disagree about unanswerable")

            gold = r["gold"]
            if ("gold_mode" in r) != (len(gold) > 1) or str(r.get("gold_mode", "any")).lower() not in ("any", "all"):   # capitals ignored
                bad("gold_mode must be 'any' or 'all' (capitals ignored), and only on rows with more than one span")
            # pieces (DECISIONS 2026-10-24): in an "all" row, spans with the same "piece" number are copies of one piece
            numbered = [g for g in gold if "piece" in g]
            if numbered:
                if r.get("gold_mode", "any").lower() != "all" or len(numbered) != len(gold):
                    bad("piece numbers: only in 'all' rows, and then on every span")
                elif not all(isinstance(g["piece"], int) and g["piece"] >= 1 for g in gold) or len({g["piece"] for g in gold}) < 2:
                    bad("piece numbers must be whole numbers from 1, with at least two different pieces")
            spans = sorted((g["doc"], g["start"], g["end"]) for g in gold)
            for a, b in zip(spans, spans[1:]):
                if a[0] == b[0] and b[1] < a[2]:
                    bad("gold spans overlap")

            for g in gold:
                text = texts.get(g["doc"])
                if text is None:
                    bad(f"unknown doc {g['doc']}")
                    continue
                if not (0 <= g["start"] < g["end"] <= len(text)):
                    bad(f"span {g['start']}-{g['end']} out of bounds")
                    continue
                if len(gold) > 1 and "text" not in g:
                    bad("multi-span row: every span needs its own text")
                    continue
                expected = g["text"] if len(gold) > 1 else r["reference_answer"]
                if text[g["start"]:g["end"]] != expected:
                    bad(f"text[{g['start']}:{g['end']}] = {text[g['start']:g['end']]!r}, expected {expected!r}")
                if r["source"] != "squad_v2" and (bad_ending(expected) or bad_start(expected)):   # SQuAD's text kept as given
                    bad(f"marked text has leading/trailing space or punctuation: {expected!r}")
            for ev in r.get("evidence", []):                      # verified passages behind a false premise or a trap
                text = texts.get(ev["doc"])
                if text is None or not (0 <= ev["start"] < ev["end"] <= len(text)) or text[ev["start"]:ev["end"]] != ev.get("text"):
                    bad(f"evidence span does not match the file: {ev.get('doc')} {ev.get('start')}-{ev.get('end')}")
            if len(gold) > 1 and r["reference_answer"] != gold[0].get("text"):
                bad("reference_answer must equal the first span's text")
        if prefix == "fa-":                                   # the split must follow the seeded rule (evaluation/splits.py)
            expected_split = fastapi_splits(file_rows)
            problems += [f"{path} {r['id']}: split {r['split']!r}, the seeded rule gives {expected_split[r['id']]!r}"
                         for r in file_rows if expected_split.get(r["id"]) != r["split"]]

    ids = Counter(r["id"] for r in rows)
    problems += [f"duplicate id {i}" for i, n in ids.items() if n > 1]

    print(" | ".join(f"{c}: {len(t)} files" for c, t in corpus_texts.items()) + f" | {len(rows)} rows, {sum(len(r['gold']) for r in rows)} gold spans")
    for (source, qtype), n in sorted(Counter((r["source"], r["type"]) for r in rows).items()):
        print(f"  {source:13} {qtype:13} {n}")
    print("  tags:", dict(sorted(Counter(t for r in rows for t in r.get("tags", [])).items())))
    split_counts = Counter((r["split"], r["type"]) for r in rows)
    print(f"  split: dev {split_counts[('dev', 'lookup')]} answerable + {split_counts[('dev', 'unanswerable')]} unanswerable | "
          f"holdout {split_counts[('holdout', 'lookup')]} answerable + {split_counts[('holdout', 'unanswerable')]} unanswerable")
    if problems:
        print(f"\n{len(problems)} problem(s):")
        print("\n".join("  " + p for p in problems))
        sys.exit(1)
    print("All rows pass.")


if __name__ == "__main__":
    main()
