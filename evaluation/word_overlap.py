# How much of each question's wording also appears in the paragraph holding its answer (a rough leakage check,
# DATA_NOTES.md). A question word (letters only, longer than 3 letters, lowercased) counts if the same whole word appears
# in that paragraph. For several marked places, the best-matching one counts. Also checks the FastAPI `paraphrase` tag:
# those questions were written to share few words with the docs (DECISIONS 2026-10-24).
import json
import re
from statistics import mean

SETS = {"squad": ("evaluation/squad/docs", ["evaluation/squad/questions.jsonl", "evaluation/squad/questions_handwritten.jsonl"]),
        "fastapi": ("evaluation/fastapi/docs", ["evaluation/fastapi/questions.jsonl"])}


def paragraph(text, start):
    begin = text.rfind("\n\n", 0, start)
    end = text.find("\n\n", start)
    return text[begin + 2 if begin != -1 else 0:end if end != -1 else len(text)]


def overlap(question, paragraphs):
    q_words = [w for w in re.findall(r"[a-z]+", question.lower()) if len(w) > 3]
    if not q_words:
        return None
    return max(sum(w in set(re.findall(r"[a-z]+", p.lower())) for w in q_words) / len(q_words) for p in paragraphs)


def main():
    for corpus, (docs, files) in SETS.items():
        texts, scores = {}, {}
        for path in files:
            for line in open(path, encoding="utf-8"):
                r = json.loads(line)
                if not r["gold"]:
                    continue                                   # unanswerable rows have no answer paragraph
                paras = []
                for g in r["gold"]:
                    t = texts.setdefault(g["doc"], open(f"{docs}/{g['doc']}", encoding="utf-8").read())
                    paras.append(paragraph(t, g["start"]))
                s = overlap(r["question"], paras)
                if s is None:
                    continue
                scores.setdefault(r["source"], []).append(s)
                if corpus == "fastapi":
                    key = "paraphrase-tagged" if "paraphrase" in r.get("tags", []) else "not tagged paraphrase"
                    scores.setdefault(key, []).append(s)
        for group, s in scores.items():
            print(f"{corpus:8} {group:22} {len(s):3} questions   average overlap {mean(s):.0%}")


if __name__ == "__main__":
    main()
