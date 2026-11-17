# Data notes

What I looked at in the two test sets: what's in them, how they were checked, what's hard, what I fixed, and what's missing. The rules for grading them are in `GRADING_RULES.md`. The SQuAD set (week 1) comes first; the FastAPI set (week 3) is at the end.

# SQuAD set (week 1)

## What's in the set

**Corpus.** 32 Wikipedia articles in `evaluation/squad/docs/`, one file per article with its paragraphs joined, 989,162 characters in total — 457 chunks at 500 tokens with 10% overlap, counted with bge-small's tokenizer. Built by `evaluation/build_squad_set.py` from `rajpurkar/squad_v2` with a fixed random seed, so a re-run gives the same files.
- **20 question articles** from the SQuAD v2 validation set — all questions come from these. 566,563 characters.
- **12 distractor articles** from the SQuAD v2 train split, picked because their topic is close to a question article: Seven Years' War (French and Indian War is part of it), Protestantism (Huguenot), Northwestern University (University of Chicago), San Diego and Santa Monica (Southern California, Fresno), Florida (Jacksonville), Alps (Rhine), Geological history of Earth (Geology), British Empire (Imperialism), European Central Bank (EU law), Electric motor (Steam engine), Internet service provider (Packet switching). They have no questions; they give the search similar text to get wrong. Same 2016 Wikipedia text and cleaning as the rest. Adding them changed nothing in the existing files or questions (checked byte for byte).

**Questions.** 87 rows in three files:

| Source | File | Answerable | Unanswerable | Total |
|---|---|---|---|---|
| SQuAD v2 (`sq-`) | `questions.jsonl` | 40 | 10 | 50 |
| Hand-written by me (`hw-`) | `questions_handwritten.jsonl` | 12 | 7 | 19 |
| Edge-case examples, LLM-written (`ec-`) | `questions_edgecases.jsonl` | 14 | 4 | 18 |
| **Total** | | **66** | **21** | **87** |

- **How the hand-written questions were made.** I wrote 22 questions from short topic summaries of the articles — written by an LLM that read each article and was told to describe what it covers, not the answers or its wording — without reading the article text myself, the way a real user would ask. Sorted with the labeling rules, they became 19 rows; questions that were opinion or needed outside knowledge were left out (for example "Are the Normans more aggressive than the Vikings?").
- **How the edge-case questions were made.** Written by an LLM after reading the passages, as worked examples of hard question kinds. Because they were written while looking at the text, they are never mixed into the SQuAD-vs-hand-written comparison.
- **Tags** (question kinds, from GRADING_RULES.md edge cases 11–15): exclusion 7, false-premise 6, partly-answerable 5, chronology 3, conflicting 2.
- **Dev / holdout split** (Marina's review): 30% of each source × type group (edge-case rows: of each tag) is locked as holdout by a seeded shuffle — dev 60 rows (46 answerable), holdout 27 rows (20 answerable; every question kind appears in both; of my own questions: hw-004, 005, 008, 010, 013, 015). Tuning uses dev only; holdout is scored once at the end of each week in which settings were tuned on dev (first in week 3).
- **Rows with several marked places:** 20 (15 `any`, 5 `all`). All others have one. Open questions with several correct answers ("what is the role of…", "what is special about…") have every answer the documents give marked, as `any`.
- **Answer length:** SQuAD answers are short — median 14 characters, 32 of 40 at 30 characters or less (for example "Normandy", "the oil shock"). Hand-written answers are longer — median 89 characters per question (36 marked places in all) — because my questions ask "why" and "what" more often, and the answer is a phrase or a sentence.
- **Coverage of the articles:** 18 of the 20 question articles have at least one answerable question; Prime_number.txt (damaged text, see below) and University_of_Chicago.txt have none. The rest are uneven — Ctenophora.txt has 7, two articles have 1.

**License.** SQuAD v2 and the Wikipedia text are under CC BY-SA 4.0 (Rajpurkar et al., 2018).

## How it was checked

- `evaluation/check_questions.py` checks every row against the rules in GRADING_RULES.md: the text at each marked position matches the stored answer exactly, positions are inside the file, fields and tags are valid, ids are unique, files have plain `\n` line endings. It covers all 118 marked answer places in the 66 answerable rows (114 until 2026-10-24, when unmarked copies in ec-008, ec-011 and ec-012 were marked) — every one, not a sample — and all pass. (As a one-off manual test, I broke one position on purpose; it caught it.)
- Whether the unanswerable rows are really unanswerable can't be checked by a script: that was a keyword search plus LLM helpers reading every hit, then checked by me.
- The 10 SQuAD unanswerable questions were checked against all 20 question articles, not only the paragraph SQuAD wrote them from (SQuAD only promises the answer isn't in that one paragraph).
- After adding the 12 distractor articles, every question was re-checked against them (an exact-text script plus three LLM helpers reading every plausible hit, then checked by me): all unanswerable questions were still unanswered, no partly answerable question gained its missing part, and none of the answers had another copy in the new files (checked 2026-10-12, when the set had 65 answerable rows).

## Bug found while checking

The first version of the script wrote each line break on Windows as two characters (`\r\n`), while the positions were counted with one. On disk, every paragraph after the first was shifted against the labels. It didn't show up at first because Python's normal file reading converts `\r\n` back to `\n`. Any tool reading the raw file — or Git converting line endings — would have seen wrong positions. Fixed by writing files with `newline="\n"` and adding `.gitattributes`; the check script now reads files without conversion so this can't hide again.

## Labels I fixed

- **sq-045** "Prices remained stable until what?" — SQuAD says unanswerable, but its own paragraph says "Until the oil shock, the price had also remained fairly stable". Relabeled as answerable, answer "the oil shock".
- **sq-028** "Who was the world's second largest oil producer?" — SQuAD's answer is "Iran", but the text says Iran was the second-largest oil *exporter*, which is a different claim. Relabeled as unanswerable (false premise).
- **Three more SQuAD labels were wrong** (found 2026-10-13 by checking every SQuAD row against the whole corpus): **sq-024** SQuAD says "28 days", the text says "*more than* 28 days"; **sq-030** SQuAD marks "5th century", but the text says the tribes crossed "in the Migration period" (the 5th century is when their kingdoms were established); **sq-039** SQuAD's "ten times more" is the Shah of Iran's quoted demand, while the documented rise is from $3 to nearly $12 a barrel, about four times.
- Four SQuAD open questions had a second valid answer in the documents that SQuAD didn't mark (sq-007, sq-012, sq-013, sq-035): added as extra places. Three thin SQuAD spans widened to the full answer (sq-006, sq-008, sq-032).
- Five SQuAD "no answer" rows now say what the documents *do* say next to the trap (e.g. sq-042: coal, not steam); sq-042 and sq-048 tagged false-premise.
- All SQuAD fixes live in the `FIXES` table in build_squad_set.py, so re-running it keeps them.
- In my own rows: answer marks shortened to the shortest text that answers (hw-001 went from 700 characters to 48), every copy of an answer marked (hw-006 now lists 4 places, hw-007 2), and hw-019 re-marked to the actual reasons (replacement by electric motors and internal combustion engines; boiler weight and power-to-weight ratio).
- **expected_answer added to every row** (Marina's review): `reference_answer` holds the evidence text, `expected_answer` what a correct written answer says — they often differ (ec-011: evidence "By the end of the embargo in March 1974", answer "Yes").
- **A second review of my own and the edge-case rows** (2026-10-13) found more: open questions where only one of several correct answers was marked (hw-007, hw-011, hw-018, hw-019, ec-009), copies not marked (ec-018: "South Africa" appears in 7 more passages), wrong details (ec-018's first arrival is 1652, not 1671; hw-006 overclaimed a fossil find in China), and hw-008 is partly answerable (the EU customs union manages imports from non-member states). All fixed. Lesson: open questions are hard to label completely — the reason for a second labeler.

## What looks hard

- **Most of SQuAD's unanswerable questions are one-word-swap traps.** Of the 9 that SQuAD marked unanswerable and still are (sq-045 turned out answerable), 7 swap one word next to a real fact; the other two ask for something the text never gives (a reason, a birth date). sq-042 asks how much *steam* Watt's engine used; the paragraph says "half as much *coal*". sq-049 asks for one of the most *common* occupations; the text says construction is one of the most *dangerous*. A system that doesn't notice the swap answers confidently and wrongly.
- **My unanswerable questions are realistic.** Questions about things that simply aren't covered: "Did the restaurant Normans diner come from Normans or Normandy?", "Why don't Canadian families prefer private schools?".
- **Trap passages.** hw-009 "Is Fresno known for many crimes like lootings?" — the only crime passage is about one neighborhood, not the city, and says nothing about looting. The search will likely return it, and an LLM may wrongly answer "yes".
- **Exclusion questions.** "Apart from Japan, how did other East Asian countries deal with the oil embargo?" — the Japan passage matches most of the words, but no file says how any other East Asian country dealt with the embargo.
- **Questions that need geography.** hw-001 asks about "Asian countries": Saudi Arabia and Kuwait (West Asia) drove the embargo, Japan was hit by it. A search that links "Asian" only to Japan finds half of it.
- **Near misses in the distractor articles.** Passages on the right topic that don't answer: San_Diego.txt says California "was admitted to the United States in 1850" but not that it was a free state (sq-036); San Diego and Santa Monica give under-18 figures for their own cities, not Jacksonville (sq-031); Protestantism.txt says Huguenots fled to "England, the Netherlands… and the English and Dutch overseas colonies" without naming South Africa (ec-018); Alps.txt pairs the Rhine and other rivers with "the North Sea, the Mediterranean Sea…" as a group (ec-004).
- **Questions that only make sense next to their paragraph.** Some SQuAD questions were written while looking at one paragraph and are unclear on their own — sq-003 "By what other name was the Gate known?" (which gate?).
- **Damaged text.** Prime_number.txt lost its maths formulas when SQuAD was made ("…any integer between 2 and ."). No questions were written on it.
- **Answer words that repeat.** "Normandy" appears 23 times in Normans.txt; only the right sentence counts.

## A first look at word overlap

A simple count, done by `evaluation/word_overlap.py`: what share of each question's words (letters only, longer than 3 letters) also appear as whole words in the paragraph that holds its answer.
- SQuAD questions: 60% on average (40 questions).
- My hand-written questions: 41% on average (12 questions).

(First counted as 59% and 39% with only the first marked place; since 2026-10-24 a question with several marked places counts its best-matching one.)

So SQuAD questions repeat the passage's wording much more than mine do. That's the effect that makes keyword search look strong on SQuAD. This is a rough first read — a plain word count on 12 hand-written questions — not a measurement. In week 2, BM25 scored lower on the hand-written questions and bge-small didn't, but with 8 dev questions that isn't shown, and the groups differ in more than wording (DECISIONS, section 2).

## What's missing

- **Question variety in the main set.** SQuAD has only short lookups and unanswerables. The harder kinds (exclusion, conflicting facts, chronology, false premise, partly answerable) have 2–7 worked examples each — enough to make the rules exact, not enough to measure. Marina's revised timeline (Oct 15) drops CRAG and HotpotQA and keeps the focus on the FastAPI docs with my own questions (Oct 27), so per-kind numbers stay illustrations in this cohort; candidate datasets per kind are listed in the decision log (docs/DECISION_LOG_FULL.md) for later.
- **Size.** SQuAD has 40 answerable questions (66 across all three files). At a 70% score, 66 questions give roughly ±11 points of uncertainty (±14 for SQuAD's 40, GRADING_RULES), so small differences between two methods can be chance.
- **Real-user questions at scale.** Only 12 answerable hand-written questions here; the FastAPI set (week 3, below) adds 29.
- **Other copies of SQuAD answers.** SQuAD marks one place per answer; I haven't searched its 40 answerable rows for other copies inside the 20 question articles (the 12 distractor articles were checked: no copies). Safeguard: any SQuAD question graded "not found" whose answer text appears in a returned chunk gets checked by hand.
- **Corpus size.** 457 chunks at 500 tokens after adding the distractors — at the low end of the 500–2,000 chunks per corpus planned in the scoping doc. The FastAPI corpus is bigger: 592 chunks at 500 tokens, 1,430 at 200, 1,091 structure chunks.

## Baseline

The line every method has to beat is **BM25**, plain keyword search: it reads the question and picks the chunks that contain its words (rare words count more). It is free, instant and has no AI in it, so it is the simplest method that actually works. Every table shows BM25 as a row, and each other method's MRR gap to BM25 with its bootstrap range and better/worse count (GRADING_RULES section 6).

A **random-order** run is graded only as a ruler check (GRADING_RULES section 6): expected about 2%, week 2 gave 0–4%. It is not a baseline — everything beats it (Marina's review, comment 13).

## Do the scoping-doc targets still make sense?

- **No recall target is set yet** (the scoping doc says TBD): Marina's advice is to find the baseline first, and SQuAD is too easy for keyword search to set a useful one, so it waited for the FastAPI baseline, which now exists (see the FastAPI section): a target can be discussed, or left unset on purpose.
- **"100–150 questions"**: 194 now (150 answerable): 87 SQuAD, 107 FastAPI.
- **"500–2,000 chunks per corpus"**: 457 with the distractor articles — just at the low end (see above).
- **One line in the scoping doc needs updating:** it says the hand-written questions are written "after reading the documents". In week 1 they were written from summaries without reading the text, so they give a cleaner word-overlap comparison.

# FastAPI set (week 3)

## What's in the set

**Corpus.** 98 pages of the FastAPI documentation in `evaluation/fastapi/docs/` (tutorial, advanced guide, and 12 top-level pages where FastAPI explains itself), from FastAPI commit 7a0a3f0, about 107,000 words and 242,000 bge tokens, with 721 code blocks and 421 tip/warning boxes. Built by `evaluation/build_fastapi_set.py`: include lines replaced by the code they point to (as a reader sees the page), only the first tab of each version group kept, heading anchors removed, and no second fence added when a page already opens one around an include (fixed 2026-10-24). MIT licence, kept in `evaluation/fastapi/LICENSE`. Tables are nearly absent (17 table lines), so answers in tables can't be measured here. Chunks: 592 at 500 tokens, 1,430 at 200, 1,091 by structure.

**Questions.** 107 rows in `evaluation/fastapi/questions.jsonl` (ids `fa-001` to `fa-107`):

| Source | Answerable | Unanswerable | Total |
|---|---|---|---|
| Hand-written by me (`fa-001` to `fa-040`) | 29 | 11 | 40 |
| LLM-written in my style (`fa-041` to `fa-100`) | 48 | 12 | 60 |
| LLM-written exact-term questions (`fa-101` to `fa-107`) | 7 | 0 | 7 |
| **Total** | **84** | **23** | **107** |

- **How my questions were written.** Topic by topic, from short summaries, plain technical briefings or the real pages; the hard and trick ones from the real pages. My original typing is kept in `question_as_typed` (24 rows). Not recorded per row: which of the three each question came from.
- **How the LLM-written questions were written.** In my style and with my kind of thinking, approved by me before labeling, written without typos. They include 12 deliberately reworded questions (tag `paraphrase`; measured below), exclusion and chronology questions, and no "conflicting" ones (no two pages actually disagree). The 7 exact-term questions were added after the review found none of that kind; two were meant to need linking two passages, but both labelers found a single passage that answers each.
- **Kinds:** how-to 27, yes/no 19, why 17, fact 15, list 12, exact term 7, comparison 5, chained 5. **Tags:** partly-answerable 16, false-premise 13, paraphrase 12, exclusion 6, chronology 4.
- **Answer shape:** 39 rows need several pieces (`all`, every one with piece numbers: same number = copies of one piece), 25 have several alternative places (`any`), 20 have one place, 23 have none. 417 marked places in all (as of 2026-11-10, after the six key fixes logged in DECISIONS).
- **Dev / holdout split:** 30% of each source held out by a seeded shuffle (`evaluation/splits.py`); the 7 exact-term questions were split on their own, so adding them moved no earlier question. Dev: 59 answerable (20 mine, 39 LLM-written) + 16 unanswerable. Holdout: 25 answerable (9 mine, 16 LLM-written) + 7 unanswerable. `check_questions.py` verifies the split.

## How it was labeled and checked

1. Two labelers (AI helpers) marked every question independently, from the 98 pages only, under written rules: every copy of an answer in every file; each copy understandable on its own; for answers that need several pieces, a piece number per span (AND across pieces, OR across copies); proof of absence (the searches and their hit counts) for unanswerable rows; the contradicting passage for false premises.
2. I compared them question by question and settled every difference from the page text (56 of the first 100 differed; 12 only by a missing field). Rule used: a piece is one fact the answer needs; facts in one passage are one piece; list items one span each; a copy that needs a bridge is rejected.
3. Two more independent checks: shown only the question and the marked text, can it be answered? And is every claim in the expected answer in the marked text? (21 answers trimmed, 3 rows retagged partly-answerable, some spans widened or dropped.)
4. I reviewed and accepted the set.
5. **A second full check** before PR #3 (five checkers, every row, all 98 pages), after a spot check found real problems in 3 of 17 rows. 58 of 100 were fine; 42 needed a fix: about half were notes that contradicted their data, the rest real (copies inside one piece that said different things, missing copies or alternatives, spans that didn't stand alone, answers claiming more than the marked text). All fixed and re-checked by script.
6. `check_questions.py` checks every marked place against the file (character for character), the start and end of each marked text, piece numbers, evidence spans and the split; all pass.
7. **Key changes on 2026-11-09**, from the check of the answer labels (below): fa-088 gained the second copy its own note names (the command for the preprocessed openapi.json file), so it is now a `gold_mode: any` row with two places; the search run was re-done (results/2026-11-09_000430_dev) and the headline numbers did not change. fa-002: the documents also say FastAPI was inspired to be a micro-framework unlike Django; not added, because the question is open-ended and a further required piece would change what "found" means; recorded as a known gap. A re-check of 12 sampled keys found every span exact and one key incomplete: fa-020 missed two copies of its piece 5 (`tutorial__response-model.md`, lines 105 and 288); both were added the same day (Kanwal agreed). One incomplete key in a sample of 12 means the other keys are not claimed to be complete either: pooling is the check for that (built 2026-11-10; not yet run on the hand-checked sets).

## Word overlap

`evaluation/word_overlap.py`: my FastAPI questions share 31% of their words with the paragraph holding the answer, the LLM-written ones 29%; the 12 `paraphrase` questions share 20%, the others 32%. So the paraphrase tag is confirmed by measurement, and both writers' FastAPI questions are far from SQuAD's 60%.

## Results

Found within the 2,000-token budget (dev results/2026-10-25_011601_dev; holdout results/2026-10-25_010756_holdout, scored once on the checked keys; an earlier holdout run that morning, before the last key check, is not counted; one holdout key, fa-022, was tightened on 2026-11-10 and the holdout was not scored again): my questions, dev (20) best structure chunks + bge-small 65%, BM25 at 500 tokens 45%; holdout (9) all setups 56% except BM25 at 500 tokens 44%, too few to separate. LLM-written, dev (39) best structure chunks + hybrid 79%, every BM25 setup clearly worse; holdout (16) best 500-token chunks + hybrid 75%, the dev pick (structure + hybrid) 69% and not clearly worse. Lists are rarely complete in the top 10 (an "all" row needs every item; the share of pieces column shows the near misses), and many answers sit across element types ("mixed").

## Answer labels (week 4)

- **Sample.** 60 written answers to FastAPI dev questions (`evaluation/fastapi/answer_sample.jsonl`): all 33 trap questions plus 27 others drawn with seed 42, one answer per question, the nine setups dealt out evenly (6-7 answers each). Labeled blind (no setup, no search score) in shuffled order. Traps are 55% of the sample against 44% of the dev set, so the judge's agreement is reported per group (trap / other) as well as overall.
- **Final labels** (2026-11-09): faithful 44 yes / 16 no; correct 32 / partly 16 / wrong 12.
- **Which label is mine.** `evaluation/fastapi/answer_labels.jsonl` keeps one line per click. My independent label for an answer is the first one saved. Later lines are labels after Claude's check: on items 1 and 5 I re-clicked after we discussed the quotes; the others were typed by Claude at my instruction (marked `saved_by`), each with its reason.
- **Item 3** is not independent: it was Claude's worked example before I labeled it (recorded in DECISIONS, not as a field in the file).
- **Flaw in the final check.** My labels were in the checkers' input files, so the checkers saw them before judging.
- **My notes** in the labels file are kept exactly as typed: raw notes, never edited.

## What's missing

- **A human second labeler.** Both labelers and both checkers were AI helpers; they can share a blind spot. The second full check found that the first round missed things, so a human check of a sample is still worth doing.
- **Kinds with few questions:** comparison and chained have 5 each, exact term 7; per-kind results for them are examples, not measurements. No answer sits in a table.
- **Size.** 59 answerable dev questions (20 mine, 39 LLM-written): at about 60% found, roughly ±21 and ±15 points of uncertainty per group, so results are directional (Marina: "fine to just point out that the results are directional").
