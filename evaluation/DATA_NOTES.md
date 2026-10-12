# Data notes — week 1 (TEMPLATE: fill in after the data exists)

## What's in the set
- Corpus: 20 Wikipedia articles from SQuAD v2, one file per article (paragraphs joined), in `evaluation/squad/docs/`. Article files: ___ ; total characters: ___ .
- Questions: `evaluation/squad/questions.jsonl` — ___ rows.
  - by source: squad_v2 ___ / hand-written ___
  - by type: lookup ___ / unanswerable ___ (no comparison, multi-hop, list or reasoning questions yet — by design this week)
  - answer length: short facts (1–5 words) ___ ; longer spans ___

## Hand-check
Rows checked: ___ (ids). All `text[start:end]` matched the reference answer: yes / no (if no: which, and what was done).

## Base rate
Random chunk order, hit rule as in GRADING_RULES.md: ___ % hit at top-5 (or: "to be measured in week 2 with the scorer").

## What looks hard
- (e.g.) questions whose answer is a number buried in a long sentence; questions that paraphrase heavily; unanswerables that look answerable.

## What's missing (and the plan)
- Question-type variety: SQuAD is lookups + unanswerables only. Plan: CRAG (or EnterpriseRAG-Bench) subset in week 3–4 for comparison / aggregation / multi-hop / set / false-premise, scored at document level; HotpotQA slice ~week 4 for multi-hop; FastAPI docs with my own questions in week 3.
- Known bias: SQuAD questions reuse the passage's wording (annotators wrote them while reading the paragraph), so keyword search will look strong here. My ___ hand-written questions are the first read on that gap.

## Do the scoping-doc targets still make sense?
(After the base rate: yes / adjust ___ )
