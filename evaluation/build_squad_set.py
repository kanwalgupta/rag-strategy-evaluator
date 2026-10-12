# Build the week-1 test set from SQuAD v2: one file per article, 40 answerable + 10 unanswerable questions,
# plus close-topic distractor articles (see DISTRACTORS at the end).
import json, random, os
from urllib.parse import unquote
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

# SQuAD marks these unanswerable, but their own paragraph answers them (checked by hand, 2026-10-11).
RELABEL = {"Prices remained stable until what?": "the oil shock"}   # "Until the oil shock, the price had also remained fairly stable"
# SQuAD gives these an answer, but the text doesn't say what the question asks (checked by hand, 2026-10-11).
NOT_ANSWERED = {"Who was the world's second largest oil producer?"}  # text says Iran was the second-largest oil *exporter*

with open("evaluation/squad/questions.jsonl", "w", encoding="utf-8", newline="\n") as f:
    for i, r in enumerate(picked, 1):
        doc = f"{r['title'].replace(' ', '_')}.txt"
        if r["question"] in NOT_ANSWERED:
            gold, qtype, ref = [], "unanswerable", "NOT IN CORPUS"
        elif r["answers"]["text"]:
            ans = r["answers"]["text"][0]
            start = para_offset[(r["title"], r["context"])] + r["answers"]["answer_start"][0]
            gold = [{"doc": doc, "start": start, "end": start + len(ans)}]
            qtype, ref = "lookup", ans
        elif r["question"] in RELABEL:
            ans = RELABEL[r["question"]]
            assert r["context"].count(ans) == 1                   # the answer text appears exactly once in its paragraph
            start = para_offset[(r["title"], r["context"])] + r["context"].index(ans)
            gold = [{"doc": doc, "start": start, "end": start + len(ans)}]
            qtype, ref = "lookup", ans
        else:
            gold, qtype, ref = [], "unanswerable", "NOT IN CORPUS"
        out = {"id": f"sq-{i:03d}", "question": r["question"], "type": qtype,
               "source": "squad_v2", "gold": gold, "reference_answer": ref}
        if r["question"] in NOT_ANSWERED:
            out["tags"] = ["false-premise"]
            out["note"] = "SQuAD answer was 'Iran', but the file says Iran was the second-largest oil exporter, not producer. Relabeled 2026-10-11."
        if r["question"] in RELABEL:
            out["note"] = "SQuAD marks this unanswerable, but its own paragraph says 'Until the oil shock, the price had also remained fairly stable'. Relabeled 2026-10-11."
        f.write(json.dumps(out) + "\n")

# Distractor articles: close topics from SQuAD's train split (same 2016 Wikipedia text, same cleaning), so the search
# has similar-looking text to get wrong. They only add files; no question is drawn from them.
DISTRACTORS = ["Seven_Years%27_War", "Protestantism", "Northwestern_University", "San_Diego", "Santa_Monica,_California",
               "Florida", "Alps", "Geological_history_of_Earth", "British_Empire", "European_Central_Bank",
               "Electric_motor", "Internet_service_provider"]
train = load_dataset("rajpurkar/squad_v2", split="train")
distractor_text = {}
for r in train:
    t, c = r["title"], r["context"]
    if t in DISTRACTORS and c + "\n\n" not in distractor_text.get(t, ""):
        distractor_text[t] = distractor_text.get(t, "") + c + "\n\n"
assert set(distractor_text) == set(DISTRACTORS)
for t, text in distractor_text.items():
    with open(f"evaluation/squad/docs/{unquote(t)}.txt", "w", encoding="utf-8", newline="\n") as f:   # %27 -> '
        f.write(text)

print(f"{len(article_text)} article files + {len(distractor_text)} distractor files, {len(picked)} questions")
