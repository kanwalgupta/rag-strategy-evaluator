# Build the week-1 test set from SQuAD v2: one file per article, 40 answerable + 10 unanswerable questions.
import json, random, os
from datasets import load_dataset

random.seed(42)
ds = load_dataset("rajpurkar/squad_v2", split="validation")

titles = sorted(set(ds["title"]))
random.shuffle(titles)
chosen = titles[:20]
rows = [r for r in ds if r["title"] in chosen]

# One file per article: join its paragraphs; remember where each paragraph starts inside the file.
os.makedirs("evaluation/squad/docs", exist_ok=True)
article_text, para_offset = {}, {}
for r in rows:
    t, c = r["title"], r["context"]
    if (t, c) in para_offset:
        continue
    if t not in article_text:
        article_text[t] = ""
    para_offset[(t, c)] = len(article_text[t])          # where this paragraph starts in the article file
    article_text[t] += c + "\n\n"
for t, text in article_text.items():
    with open(f"evaluation/squad/docs/{t.replace(' ', '_')}.txt", "w", encoding="utf-8", newline="\n") as f:
        f.write(text)

answerable = [r for r in rows if r["answers"]["text"]]
unanswerable = [r for r in rows if not r["answers"]["text"]]
random.shuffle(answerable); random.shuffle(unanswerable)
picked = answerable[:40] + unanswerable[:10]

with open("evaluation/squad/questions.jsonl", "w", encoding="utf-8", newline="\n") as f:
    for i, r in enumerate(picked, 1):
        doc = f"{r['title'].replace(' ', '_')}.txt"
        if r["answers"]["text"]:
            ans = r["answers"]["text"][0]
            start = para_offset[(r["title"], r["context"])] + r["answers"]["answer_start"][0]
            gold = [{"doc": doc, "start": start, "end": start + len(ans)}]
            qtype, ref = "lookup", ans
        else:
            gold, qtype, ref = [], "unanswerable", "NOT IN CORPUS"
        f.write(json.dumps({"id": f"sq-{i:03d}", "question": r["question"], "type": qtype,
                            "source": "squad_v2", "gold": gold, "reference_answer": ref}) + "\n")

print(f"{len(article_text)} article files, {len(picked)} questions")
