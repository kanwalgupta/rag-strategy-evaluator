# Data notes — week 1

What I looked at in the week-1 test set: what's in it, how it was checked, what's hard, what I fixed, and what's missing. The rules for grading it are in `GRADING_RULES.md`.

## What's in the set

**Corpus.** 32 Wikipedia articles in `evaluation/squad/docs/`, one file per article with its paragraphs joined, 989,162 characters in total — 457 chunks at 500 tokens with 10% overlap, counted with bge-small's tokenizer (measured in week 2; the week-1 estimate was about 490). Built by `evaluation/build_squad_set.py` from `rajpurkar/squad_v2` with a fixed random seed, so a re-run gives the same files.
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

- `evaluation/check_questions.py` checks every row against the rules in GRADING_RULES.md: the text at each marked position matches the stored answer exactly, positions are inside the file, fields and tags are valid, ids are unique, files have plain `\n` line endings. It covers all 114 marked answer places in the 66 answerable rows — every one, not a sample — and all pass. (As a one-off manual test, I broke one position on purpose; it caught it.)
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
- SQuAD questions: 59% on average (40 questions).
- My hand-written questions: 39% on average (12 questions).

So SQuAD questions repeat the passage's wording much more than mine do. That's the effect that makes keyword search look strong on SQuAD. This is a rough first read — a plain word count on 12 hand-written questions — not a measurement. The real test comes in week 2: do search methods score lower on the hand-written questions? (Week 2: BM25 does, bge-small doesn't, but with 8 dev questions that isn't shown, and the groups differ in more than wording; see DECISIONS 2026-10-18.)

## What's missing

- **Question variety in the main set.** SQuAD has only short lookups and unanswerables. The harder kinds (exclusion, conflicting facts, chronology, false premise, partly answerable) have 2–7 worked examples each — enough to make the rules exact, not enough to measure. Marina's revised timeline (Oct 15) drops CRAG and HotpotQA and keeps the focus on the FastAPI docs with my own questions (Oct 27), so per-kind numbers stay illustrations in this cohort; candidate datasets per kind are listed in DECISIONS.md for later.
- **Size.** SQuAD has 40 answerable questions (66 across all three files). At a 70% score, 40 questions give roughly ±14 points of uncertainty (±11 for 66), so a difference under about 15 points between two search methods can be chance.
- **Real-user questions at scale.** Only 12 answerable hand-written questions. More come with the FastAPI docs corpus in week 3, where I write my own questions.
- **Other copies of SQuAD answers.** SQuAD marks one place per answer; I haven't searched its 40 answerable rows for other copies inside the 20 question articles (the 12 distractor articles were checked: no copies). Safeguard in week 2: any SQuAD question graded "not found" whose answer text appears in a returned chunk gets checked by hand.
- **Corpus size.** 457 chunks at 500 tokens after adding the distractors — at the low end of the 500–2,000 chunks per corpus planned in the scoping doc. The week-3 corpora should be bigger.

## Baseline

The line every method has to beat is **BM25**, plain keyword search: it reads the question and picks the chunks that contain its words (rare words count more). It is free, instant and has no AI in it, so it is the simplest method that actually works. Week 2 measures it first, and every other method is reported as the difference from it.

A **random-order** run (all chunks in a random order, seeded per question, ignoring the question; the top 10 are graded) is also graded, but only as a check that the hit rule isn't too loose: with 457 chunks of 500 tokens it should find the answer in a random top 10 only around 2% of the time (a little more for questions with several marked places). Week 2: 0-4%. If it scores high, the rule is too generous. It is not a baseline — everything beats it, so "better than random" says nothing (Marina's review, comment 13).

## Do the scoping-doc targets still make sense?

- **No recall target is set yet** (the scoping doc says TBD). That's on purpose: Marina's advice is to find the baseline before setting a target. It gets set after the week-2 BM25 numbers. (Week 2: not set yet; it waits for the FastAPI baseline, since SQuAD is too easy for keyword search to set a useful target.)
- **"100–150 questions"**: 87 now (66 answerable). Fine for week 1; more come in week 3.
- **"500–2,000 chunks per corpus"**: 457 with the distractor articles — just at the low end (see above).
- **One line in the scoping doc needs updating:** it says the hand-written questions are written "after reading the documents". In week 1 they were written from summaries without reading the text, so they give a cleaner word-overlap comparison.
