# How much of each question's wording also appears in the paragraph holding its answer (a rough leakage check, DATA_NOTES.md).
# A question word (letters only, longer than 3 letters, lowercased) counts if the same whole word appears in that paragraph.
import json, re
from statistics import mean

DOCS = "evaluation/squad/docs"
FILES = ["evaluation/squad/questions.jsonl", "evaluation/squad/questions_handwritten.jsonl"]

def paragraph(doc, start):
    text = open(f"{DOCS}/{doc}", encoding="utf-8").read()
    begin = text.rfind("\n\n", 0, start) + 2 if text.rfind("\n\n", 0, start) != -1 else 0
    end = text.find("\n\n", start)
    return text[begin:end if end != -1 else len(text)]

scores = {}
for path in FILES:
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        if not r["gold"]:
            continue                                   # unanswerable rows have no answer paragraph
        g = r["gold"][0]
        para_words = set(re.findall(r"[a-z]+", paragraph(g["doc"], g["start"]).lower()))
        q_words = [w for w in re.findall(r"[a-z]+", r["question"].lower()) if len(w) > 3]
        if q_words:
            scores.setdefault(r["source"], []).append(sum(w in para_words for w in q_words) / len(q_words))

for source, s in scores.items():
    print(f"{source:13} {len(s):3} questions   average overlap {mean(s):.0%}")
