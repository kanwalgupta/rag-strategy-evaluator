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

# Fixes to SQuAD's own labels, found by checking every row against the whole corpus (2026-10-11 and 2026-10-13). Keyed by question.
#   gold       - exact texts in the article file that REPLACE SQuAD's span (first one = reference_answer); [] = unanswerable
#   extra_gold - exact texts ADDED next to SQuAD's span as other correct places (gold_mode "any"); (text, n) = the n-th occurrence
#   expected   - what a correct written answer says, when it differs from the marked text
FIXES = {
    "Prices remained stable until what?": {
        "gold": ["the oil shock"],
        "note": "SQuAD marks this unanswerable, but its own paragraph says 'Until the oil shock, the price had also remained fairly stable'. Relabeled 2026-10-11."},
    "Who was the world's second largest oil producer?": {
        "gold": [], "tags": ["false-premise"],
        "expected": "The documents don't say who was the second-largest oil producer; they say Iran was the world's second-largest oil exporter.",
        "note": "SQuAD answer was 'Iran', but the file says Iran was the second-largest oil exporter, not producer. Relabeled 2026-10-11."},
    "How many paid holiday days do most member states require?": {
        "gold": ["more than 28 days"],
        "expected": "More than 28 days, in national law (the EU Working Time Directive itself requires at least 4 weeks).",
        "note": "SQuAD's answer '28 days' cut off 'more than'. Fixed 2026-10-13."},
    "When did Germanic tribes cross the Rhine to migrate?": {
        "gold": ["in the Migration period"],
        "expected": "In the Migration period; by the 5th century they had established kingdoms along the Rhine.",
        "note": "SQuAD's answer '5th century' is when the kingdoms were established, not when the tribes crossed. Fixed 2026-10-13."},
    "How many times more did the other nations have to pay for oil after the surprise attack?": {
        "gold": ["the price of oil had risen from US$3 per barrel to nearly $12 globally", "ten times more"],
        "expected": "About four times: the price rose from $3 to nearly $12 a barrel. 'Ten times more' was the Shah of Iran's demand, not what was actually paid.",
        "note": "SQuAD's answer 'ten times more' is the Shah's quoted demand; the documented rise is $3 to nearly $12. Both places marked (any). Fixed 2026-10-13."},
    "When do bathyctena chuni, euplokamis stationis and eurhamphaea vexilligera  excrete secretions?": {
        "gold": ["are disturbed"], "expected": "When they are disturbed."},
    "How are ergänzungsschulen funded?": {
        "gold": ["funded in whole by charging their students tuition fees"], "expected": "Entirely by tuition fees charged to their students."},
    "What is the height of the section that turns north? ": {
        "gold": ["descends from a height of 599 m to 396 m"], "expected": "It descends from 599 m to 396 m."},
    "Which theory suggested people in the tropics were uncivilized?": {
        "extra_gold": [("environmental determinism", 1)]},
    "How is circuit switching charecterized ": {
        "extra_gold": ["a method which pre-allocates dedicated network bandwidth specifically for each communication session, each having a constant bit rate and latency between nodes"],
        "expected": "It pre-allocates dedicated bandwidth for each session, with a constant bit rate and latency; for billable services it is charged per unit of connection time, even when no data is transferred."},
    "What is the final effect of adding more and more idea strings to a load?": {
        "extra_gold": ["the tension force on a load can be multiplied"],
        "expected": "The tension force on the load is multiplied, but more string has to be pulled; the end result is conservation of mechanical energy."},
    "Under what instances can individuals rely on primary law in the Court of Justice of European Union?": {
        "extra_gold": ["the provisions of the Treaties (and EU Regulations) are directly effective, if they are (1) clear and unambiguous (2) unconditional, and (3) did not require EU or national authorities to take further action to implement them",
                       "While the Treaties and Regulations will have direct effect (if clear, unconditional and immediate)"],
        "expected": "When the Treaty provisions have direct effect, which requires them to be clear and unconditional.",
        "note": "Key fix of 2026-11-10 (Kanwal agreed): the Van Gend en Loos copy now starts at its subject ('the provisions of the Treaties'); the 'direct effect (if clear, unconditional and immediate)' copy added; the expected answer claims only what all three copies state (SQuAD's span doesn't say 'no further implementing action')."},
    # Unanswerable rows whose nearest passage is a trap: the expected answer says what the documents do say.
    "Compared to Smeaton's improvements on Newcomen's engine, how much steam did Watt's engine use?": {
        "tags": ["false-premise"],
        "expected": "The documents don't say how much steam it used; they say Watt's early engines used half as much coal as Smeaton's improved Newcomen engine.",
        "note": "Trap passage: 'Boulton and Watt's early engines used half as much coal as John Smeaton's improved version of Newcomen's.'"},
    "What are taken from the laboratory into the field?": {
        "tags": ["false-premise"],
        "expected": "The documents don't say anything is taken from the laboratory into the field; they describe samples brought from the field into the laboratory.",
        "note": "Trap passage: 'In the laboratory, stratigraphers analyze samples of stratigraphic sections that can be returned from the field'."},
    "The meeting of the what took place on 12 March 1999?": {
        "expected": "The documents don't mention a meeting on 12 March 1999; the first meeting of the new Scottish Parliament was on 12 May 1999.",
        "note": "Trap passage: 'The first meeting of the new Parliament took place on 12 May 1999.'"},
    "A committee of the President can present what?": {
        "expected": "The documents don't say; they say a committee of the Scottish Parliament can present a bill.",
        "note": "Trap passage: 'a committee of the Parliament can present a bill'."},
    "What is one of the most common occupations in the world?": {
        "expected": "The documents don't say which occupations are most common; they say construction is one of the most dangerous occupations in the world.",
        "note": "Trap passage: 'Construction is one of the most dangerous occupations in the world'."},
}
missing = set(FIXES) - {r["question"] for r in picked}
assert not missing, f"FIXES keys that match no picked question: {missing}"

def locate(item, article, doc):
    # Find an exact text in the article file; a plain string must occur exactly once, (text, n) picks the n-th occurrence.
    txt, nth = item if isinstance(item, tuple) else (item, 0)
    if nth == 0:
        assert article.count(txt) == 1, (doc, txt, article.count(txt))
    i = -1
    for _ in range(nth + 1):
        i = article.index(txt, i + 1)
    return {"doc": doc, "start": i, "end": i + len(txt), "text": txt}


def assign_splits(rows, holdout_share=0.3, seed=42):
    """rows = [(id, group)]. In each group, a seeded shuffle of the sorted ids puts the first 30% (rounded, at least 1)
    into the holdout. Same ids in -> same split out, so the holdout can't drift or be hand-picked."""
    by_group = {}
    for rid, grp in rows:
        by_group.setdefault(grp, []).append(rid)
    split = {}
    for grp, ids in sorted(by_group.items()):
        ids = sorted(ids)
        random.Random(seed).shuffle(ids)
        k = max(1, round(holdout_share * len(ids))) if len(ids) > 1 else 0
        for j, rid in enumerate(ids):
            split[rid] = "holdout" if j < k else "dev"
    return split

# Dev/holdout split: tuning happens on dev; holdout is scored once in each week that tuned settings, never used to choose them.
def has_answer(r):
    fix = FIXES.get(r["question"], {})
    base = (fix["gold"] != []) if "gold" in fix else bool(r["answers"]["text"])
    return base or bool(fix.get("extra_gold"))
splits = assign_splits([(f"sq-{i:03d}", ("squad_v2", "lookup" if has_answer(r) else "unanswerable")) for i, r in enumerate(picked, 1)])

with open("evaluation/squad/questions.jsonl", "w", encoding="utf-8", newline="\n") as f:
    for i, r in enumerate(picked, 1):
        title, doc, article = r["title"], f"{r['title'].replace(' ', '_')}.txt", article_text[r["title"]]
        fix = FIXES.get(r["question"], {})
        if "gold" in fix:
            gold = [locate(t, article, doc) for t in fix["gold"]]
        elif r["answers"]["text"]:
            ans = r["answers"]["text"][0]
            start = para_offset[(title, r["context"])] + r["answers"]["answer_start"][0]
            gold = [{"doc": doc, "start": start, "end": start + len(ans), "text": ans}]
        else:
            gold = []
        gold += [locate(t, article, doc) for t in fix.get("extra_gold", [])]
        ref = gold[0]["text"] if gold else "NOT IN CORPUS"
        out = {"id": f"sq-{i:03d}", "question": r["question"], "type": "lookup" if gold else "unanswerable",
               "source": "squad_v2", "split": splits[f"sq-{i:03d}"], "gold": gold}
        if len(gold) > 1:
            out["gold_mode"] = "any"
        else:
            for g in gold:
                g.pop("text")                                     # one-span rows keep the text only in reference_answer
        out["reference_answer"] = ref
        # expected_answer = what a correct written answer says (graded at the answer step, Nov 3-10); reference_answer = the marked evidence text.
        out["expected_answer"] = fix.get("expected", ref if gold else "The documents don't say.")
        if "tags" in fix:
            out["tags"] = fix["tags"]
        if "note" in fix:
            out["note"] = fix["note"]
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
