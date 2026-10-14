# Data notes — week 1

What I looked at in the week-1 test set: what's in it, how it was checked, what's hard, what I fixed, and what's missing. The rules for grading it are in `GRADING_RULES.md`.

## What's in the set

**Corpus.** 32 Wikipedia articles in `evaluation/squad/docs/`, one file per article with its paragraphs joined, 989,162 characters in total — about 490 chunks if cut at 500 tokens (an estimate at ~4 characters per token; the tokenizer is chosen in week 2). Built by `evaluation/build_squad_set.py` from `rajpurkar/squad_v2` with a fixed random seed, so a re-run gives the same files.
- **20 question articles** from the SQuAD v2 validation set — all questions come from these. 566,563 characters.
- **12 distractor articles** from the SQuAD v2 train split, picked because their topic is close to a question article: Seven Years' War (French and Indian War is part of it), Protestantism (Huguenot), Northwestern University (University of Chicago), San Diego and Santa Monica (Southern California, Fresno), Florida (Jacksonville), Alps (Rhine), Geological history of Earth (Geology), British Empire (Imperialism), European Central Bank (EU law), Electric motor (Steam engine), Internet service provider (Packet switching). They have no questions; they give the search similar text to get wrong. Same 2016 Wikipedia text and cleaning as the rest. Adding them changed nothing in the existing files or questions (checked byte for byte).

**Questions.** 87 rows in three files:

| Source | File | Answerable | Unanswerable | Total |
|---|---|---|---|---|
| SQuAD v2 (`sq-`) | `questions.jsonl` | 40 | 10 | 50 |
| Hand-written by me (`hw-`) | `questions_handwritten.jsonl` | 11 | 8 | 19 |
| Edge-case examples, LLM-written (`ec-`) | `questions_edgecases.jsonl` | 14 | 4 | 18 |
| **Total** | | **65** | **22** | **87** |

- **How the hand-written questions were made.** I wrote 22 questions from short topic summaries of the articles — written by an LLM that read each article and was told to describe what it covers, not the answers or its wording — without reading the article text myself, the way a real user would ask. Sorted with the labeling rules, they became 19 rows; questions that were opinion or needed outside knowledge were left out (for example "Are the Normans more aggressive than the Vikings?").
- **How the edge-case questions were made.** Written by an LLM after reading the passages, as worked examples of hard question kinds. Because they were written while looking at the text, they are never mixed into the SQuAD-vs-hand-written comparison.
- **Tags** (question kinds, from GRADING_RULES.md edge cases 11–15): exclusion 7, partly-answerable 4, false-premise 4, chronology 3, conflicting 2.
- **Rows with several marked places:** 10 (4 `any`, 6 `all`). All others have one.
- **Answer length:** SQuAD answers are short — median 12 characters, 35 of 40 at 30 characters or less (for example "Normandy", "the oil shock"). Hand-written answers are longer — median 98 characters per question (69 over all 15 marked places) — because my questions ask "why" and "what" more often, and the answer is a phrase or a sentence.
- **Coverage of the articles:** 18 of the 20 question articles have at least one answerable question; Prime_number.txt (damaged text, see below) and University_of_Chicago.txt have none. The rest are uneven — Ctenophora.txt has 7, two articles have 1.

**License.** SQuAD v2 and the Wikipedia text are under CC BY-SA 4.0 (Rajpurkar et al., 2018).

## How it was checked

- `evaluation/check_questions.py` checks every row against the rules in GRADING_RULES.md: the text at each marked position matches the stored answer exactly, positions are inside the file, fields and tags are valid, ids are unique, files have plain `\n` line endings. It covers all 78 marked answer places in the 65 answerable rows — every one, not a sample — and all pass. (As a one-off manual test, I broke one position on purpose; it caught it.)
- Whether the unanswerable rows are really unanswerable can't be checked by a script: that was a keyword search plus LLM helpers reading every hit, then checked by me.
- The 10 SQuAD unanswerable questions were checked against all 20 question articles, not only the paragraph SQuAD wrote them from (SQuAD only promises the answer isn't in that one paragraph).
- After adding the 12 distractor articles, every question was re-checked against them (an exact-text script plus three LLM helpers reading every plausible hit, then checked by me): all 22 unanswerable questions are still unanswered, no partly answerable question gained its missing part, and none of the 65 answers has another copy in the new files.

## Bug found while checking

The first version of the script wrote each line break on Windows as two characters (`\r\n`), while the positions were counted with one. On disk, every paragraph after the first was shifted against the labels. It didn't show up at first because Python's normal file reading converts `\r\n` back to `\n`. Any tool reading the raw file — or Git converting line endings — would have seen wrong positions. Fixed by writing files with `newline="\n"` and adding `.gitattributes`; the check script now reads files without conversion so this can't hide again.

## Labels I fixed

- **sq-045** "Prices remained stable until what?" — SQuAD says unanswerable, but its own paragraph says "Until the oil shock, the price had also remained fairly stable". Relabeled as answerable, answer "the oil shock".
- **sq-028** "Who was the world's second largest oil producer?" — SQuAD's answer is "Iran", but the text says Iran was the second-largest oil *exporter*, which is a different claim. Relabeled as unanswerable (false premise).
- Both fixes are inside build_squad_set.py, so re-running it keeps them.
- In my own rows: answer marks shortened to the shortest text that answers (hw-001 went from 700 characters to 48), every copy of an answer marked (hw-006 now lists 4 places, hw-007 2), and hw-019 re-marked to the actual reason ("why did the steam engine lose popularity" → boiler weight and power-to-weight ratio, not "what replaced it").

## What looks hard

- **Most of SQuAD's unanswerable questions are one-word-swap traps.** Of the 9 that SQuAD marked unanswerable and still are (sq-045 turned out answerable), 7 swap one word next to a real fact; the other two ask for something the text never gives (a reason, a birth date). sq-042 asks how much *steam* Watt's engine used; the paragraph says "half as much *coal*". sq-049 asks for one of the most *common* occupations; the text says construction is one of the most *dangerous*. A system that doesn't notice the swap answers confidently and wrongly.
- **My unanswerable questions are realistic.** Questions about things that simply aren't covered: "Did the restaurant Normans diner come from Normans or Normandy?", "Why don't Canadian families prefer private schools?".
- **Trap passages.** hw-009 "Is Fresno known for many crimes like lootings?" — the only crime passage is about one neighborhood, not the city, and says nothing about looting. The search will likely return it, and an LLM may wrongly answer "yes".
- **Exclusion questions.** "Apart from Japan, how did other Asian countries deal with the oil embargo?" — the Japan passage matches most of the words, but no file says how any other Asian country dealt with the embargo.
- **Near misses in the distractor articles.** Passages on the right topic that don't answer: San_Diego.txt says California "was admitted to the United States in 1850" but not that it was a free state (sq-036); San Diego and Santa Monica give under-18 figures for their own cities, not Jacksonville (sq-031); Protestantism.txt says Huguenots fled to "England, the Netherlands… and the English and Dutch overseas colonies" without naming South Africa (ec-018); Alps.txt pairs the Rhine and other rivers with "the North Sea, the Mediterranean Sea…" as a group (ec-004).
- **Questions that only make sense next to their paragraph.** Some SQuAD questions were written while looking at one paragraph and are unclear on their own — sq-003 "By what other name was the Gate known?" (which gate?).
- **Damaged text.** Prime_number.txt lost its maths formulas when SQuAD was made ("…any integer between 2 and ."). No questions were written on it.
- **Answer words that repeat.** "Normandy" appears 23 times in Normans.txt; only the right sentence counts.

## A first look at word overlap

A simple count, done by `evaluation/word_overlap.py`: what share of each question's words (letters only, longer than 3 letters) also appear as whole words in the paragraph that holds its answer.
- SQuAD questions: 60% on average (40 questions).
- My hand-written questions: 37% on average (11 questions).

So SQuAD questions repeat the passage's wording much more than mine do. That's the effect that makes keyword search look strong on SQuAD. This is a rough first read — a plain word count on 11 hand-written questions — not a measurement. The real test comes in week 2: do search methods score lower on the hand-written questions?

## What's missing

- **Question variety in the main set.** SQuAD has only short lookups and unanswerables. The harder kinds (exclusion, conflicting facts, chronology, false premise, partly answerable) have 2–7 worked examples each — enough to make the rules exact, not enough to measure. Plan: CRAG's labeled question types (weeks 3–4), HotpotQA for multi-passage questions (week 4); candidate extra sets per kind are listed in DECISIONS.md.
- **Size.** SQuAD has 40 answerable questions (65 across all three files). At a 70% score, 40 questions give roughly ±14 points of uncertainty (±11 for 65), so a difference under about 15 points between two search methods can be chance.
- **Real-user questions at scale.** Only 11 answerable hand-written questions. More come with the FastAPI docs corpus in week 3, where I write my own questions.
- **Other copies of SQuAD answers.** SQuAD marks one place per answer; I haven't searched its 40 answerable rows for other copies inside the 20 question articles (the 12 distractor articles were checked: no copies). Safeguard in week 2: any SQuAD question graded "not found" whose answer text appears in a returned chunk gets checked by hand.
- **Corpus size.** About 490 chunks at 500 tokens after adding the distractors — at the low end of the 500–2,000 chunks per corpus planned in the scoping doc. The week-3 corpora should be bigger.

## Base rate

The random-order base rate (shuffle the chunks, then grade with the same rules) is measured in week 2 with the grader. A rough guess for orientation only: with about 490 chunks of 500 tokens and short answers, a random top 5 should find the answer only around 1% of the time.

## Do the scoping-doc targets still make sense?

- **No recall target is set yet** (the scoping doc says TBD). That's on purpose: Marina's advice is to find the base rate before setting a target. It gets set after the week-2 numbers.
- **"100–150 questions"**: 87 now (65 answerable). Fine for week 1; more come in week 3.
- **"500–2,000 chunks per corpus"**: about 490 with the distractor articles — just at the low end (see above).
- **One line in the scoping doc needs updating:** it says the hand-written questions are written "after reading the documents". In week 1 they were written from summaries without reading the text, so they give a cleaner word-overlap comparison.
