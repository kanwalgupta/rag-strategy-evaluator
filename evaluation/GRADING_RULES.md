# Grading rules — what counts as a hit

## The rules on one page

**What is graded.** Only the search step of RAG: did the search bring back the text that contains the answer, and how high up in its list? Grading the written answer comes later, at the answer step (answers generated, 60 hand-labeled, and judged by an LLM judge checked against those labels; the combined PR #4 and #5).

**The test set.** 87 questions in three files in `evaluation/squad/`, over a corpus of 32 Wikipedia articles in `evaluation/squad/docs/`: the 20 the questions come from, plus 12 close-topic distractor articles (for example Seven Years' War next to French and Indian War, San Diego next to Southern California). The distractors have no questions of their own; they give the search similar-looking text to get wrong.

| File | Rows | What they are |
|---|---|---|
| `questions.jsonl` (ids `sq-`) | 50 — 40 answerable, 10 unanswerable | Taken from SQuAD v2, a public dataset that already has labels. Five SQuAD labels were corrected after checking (sq-024, sq-028, sq-030, sq-039, sq-045) and seven widened or given a second valid answer; every fix lives in `build_squad_set.py`. |
| `questions_handwritten.jsonl` (`hw-`) | 19 — 12 answerable, 7 unanswerable | My own questions, written from short summaries of the articles without reading the article text, the way a real user would ask. |
| `questions_edgecases.jsonl` (`ec-`) | 18 — 14 answerable, 4 unanswerable | Worked examples of hard question kinds, written by an LLM after reading the passages; every answer position checked against the files by script. Kept apart from the other two groups in every comparison. |

A second test set, for the strategy comparison: 107 FastAPI questions in `evaluation/fastapi/questions.jsonl` (ids `fa-`; 84 answerable, 23 unanswerable; 40 written by me, 67 LLM-written in my style), over 98 pages of the FastAPI documentation in `evaluation/fastapi/docs/`. Details: DATA_NOTES.

Every row stores where its answer is: file name + start and end character position. `python evaluation/check_questions.py` checks every row against this file and stops with an error if one is wrong.

**Dev and holdout.** Every row is marked `dev` (60 rows: 46 answerable) or `holdout` (27 rows: 20 answerable), and every question kind (tag) appears in both. Settings are chosen by looking at dev only. The holdout is scored once at the end of every week in which a setting was chosen by looking at dev scores (tuning), and is never used to pick a setting — it is the exam paper the student hasn't seen, so a gain that shows up on it is real. With 20 answerable holdout rows this is a habit more than a measurement; it becomes a measurement on the larger week-3 set.

**Kinds of rows.**

| Kind | What it means | How the search step is graded |
|---|---|---|
| Answerable (`type: lookup`) | The answer is in the files; its position is marked. | Scored. |
| Unanswerable (`type: unanswerable`) | No file answers it. | Not scored for search — there is no right text to find. Counted separately. At the answer step (PR #4 and PR #5) the right reply is "not in the documents". |
| Tagged kinds (`tags`) | Partly answerable, false premise, conflicting facts, exclusion ("but not…"), chronology, paraphrase (deliberately worded differently from the documents; 2026-10-24), confirmation (states a claim to confirm or deny; 2026-11-09). | A tag doesn't change grading. It lets results be split by tag, to see which kinds a search method fails on. Partly answerable rows are scored on the part that is answered; false-premise rows are unanswerable. |

**When is the answer found.** A returned chunk (or several together) must cover **at least half** of the marked answer's characters. If a question has more than one marked place, its `gold_mode` says whether **any one** is enough or **all** are needed.

**The three numbers.**
1. Found in the top 1, 3, 5 and 10 results.
2. Found within the same amount of text (2,000 tokens) — fair between big and small chunks. Built (column "budget").
3. MRR — how high the first right result is (1st = 1, 2nd = 0.5, 3rd = 0.33 … not found = 0).

**Which number picks the winner (2026-10-24).** Per question group, every setup (chunking × search) is ranked by **found within the budget**, the fair score across chunk sizes; the best is recommended (equal score: higher MRR, then faster). Setups whose gap to it could be luck (95% paired bootstrap range includes 0) are "not clearly worse"; one at least twice as fast is listed as a cheaper alternative, information only ("not significantly worse" is not "as good"). Top k and MRR explain the result; they don't pick the winner. Margins of error (Marina: "so you can see which differences are real"): the win count with the sign test, and the paired bootstrap range of the gap (10,000 rounds, seed 42; middle 95%). History: DECISIONS 2026-10-24.

Also reported, not used for ranking: "fully covered", "touched" and the share of pieces found (built, top 10), and search speed. Not built yet: "right file found", money cost for API models. Section 9 lists exactly what is built and what is not.

**What these numbers can't tell me.** SQuAD has 40 answerable questions; at a 70% score that's roughly ±14 points of uncertainty, so a difference under about 15 points between two methods can be chance. The edge-case kinds have 2 to 7 examples each — they are examples that make the rules exact, not measurements. Measuring each kind properly would need about 30 questions per kind, which this cohort's plan doesn't include (Marina's revised timeline keeps the focus on the FastAPI corpus); per-kind results stay a "where does it fail" view.

The rest of this file gives every rule in full detail, for writing the grader code and for labeling new questions.

## What this file is and who uses it

A RAG system answers a question in two steps. First, a **search** step picks a few pieces of text (chunks) out of all the documents. Second, an **LLM** reads only those chunks and writes the answer. The LLM can only use what the search hands it: if the text with the answer isn't handed over, even a very good LLM can't answer correctly.

This file is used in three ways, so it has to be exact:
- It is the **specification for the grader code** (week 2). Every rule here becomes code with a unit test. If a rule is unclear, the code would have to guess, and two people could build two different graders.
- It is the **instruction sheet for labeling** new questions — by me, by anyone else, or by an LLM helping with labeling later.
- It is the **reference for reviewers** reading the results.

The test I hold it to: someone else should be able to label questions and grade search results from this file alone, and get the same results I get.

## 1. How answers and chunks are stored

- Every answer (the "gold") is stored as a **file name, a start position and an end position** inside that file.
- Every chunk the search returns is stored the same way: file name, start, end.
- File names are compared exactly, case-sensitive, as the bare file name stored in the row (for example `Fresno,_California.txt`), never as a path.
- Positions are character positions, counted exactly the way Python counts characters in a string: Unicode characters, not bytes. The files are UTF-8 with plain `\n` line endings, enforced by `.gitattributes`. Counting any other way shifts every position.
- The start is included and the end is not, like Python slicing. So the answer text is always `text[start:end]`, and its length is `end - start`.
  Example: `Normans.txt`, start 147, end 165 → `text[147:165]` = `"a region in France"` (18 characters).
- The grader never reads or matches words. It only compares positions. This makes it simple, fast, and the same every time.

**Checks on the test set when loading.** The test set is my own data, so if any of these fail the grader stops with an error, rather than guessing:
- Every id is unique. Fields allowed: `id`, `question`, `type`, `source`, `split`, `gold`, `gold_mode`, `reference_answer`, `expected_answer`, and the optional `tags`, `note`, `kind`, `evidence` (verified passages behind a false premise or trap), `persona` (who the question writer wrote as) and `question_as_typed` (the original wording before spelling fixes). Anything else is an error.
- `split` is `dev` or `holdout` on every row.
- Every row has a non-empty `expected_answer`.
- `type` is `lookup` or `unanswerable`; `source` is `squad_v2`, `hand-written`, `llm-written` or `ragas-written` (the question writer's); every tag is one of `partly-answerable`, `false-premise`, `conflicting`, `exclusion`, `chronology`, `paraphrase`, `confirmation` (a question that states a claim and asks the reader to confirm or deny it; set by the question writer, 2026-11-09); a `kind` is one of `fact`, `exact term`, `how-to`, `why`, `yes/no`, `list`, `comparison`, `chained`.
- piece numbers appear only in "all" rows, then on every span, as whole numbers from 1 with at least two different pieces; every evidence span's text equals the file at its positions.
- A row is `type: "unanswerable"` exactly when `gold` is empty, and exactly when `reference_answer` is `"NOT IN CORPUS"`.
- Every gold `doc` is a file in the corpus, and every gold span has `0 <= start < end <= length of the file`.
- `gold_mode` is written only on rows with more than one span, and is `"any"` or `"all"` (capitals ignored, so `"All"` means `"all"`; any other word is an error). Gold spans in the same row don't overlap each other.
- On a row with more than one span, every span has a `text` field equal to `file_text[start:end]`, and `reference_answer` equals the first span's `text`. On a one-span row, `file_text[start:end]` equals `reference_answer`.

**Checks on the chunks.** A chunk is invalid if its file isn't in the corpus or its positions break `0 <= start < end <= length of the file`. All five searches (random, BM25, bge-small, hybrid, rerank) only return chunks made by our own chunker, so an invalid chunk means a bug in our code, and it **stops the run with an error** naming the chunk (decision 2026-10-18; this replaces the earlier rule that counted it as a failed search). Two places check: the chunker checks every chunk before any search runs (its text must equal `file_text[start:end]` in a file of the corpus, and it must fit bge-small's 512 tokens), and the grader refuses any chunk with `end <= start`. The loading checks above are run by `check_questions.py`; the run command does not repeat them yet.

## 2. Which questions are scored, and how results are counted

- Rows with gold spans are **answerable** and are scored. Rows with `gold: []` are **unanswerable**: the search always returns something, but there is no right text to compare it to. They are not scored for search, are counted (per group and per tag), and get graded at the answer step (PR #4 and PR #5), where the right reply is "not in the documents".
- **n** = the number of answerable rows. Every average is taken over all n rows and n is always reported next to it.
- If a search returns an empty list, returns an invalid chunk (section 1), errors, or takes longer than the time limit for a question, that question stays in n and counts as **not found** (and MRR 0). The time limit is one fixed number per run, the same for every method, set in the config and reported with the results (default 30 seconds). The number of failures is reported. *Not built yet:* the week-2 searches are local and can't time out, and any error stops the run; the time limit and failure count come with searches that call an API.
- **Dev vs holdout.** All tuning (choosing chunk size, overlap, k, rerankers, how keyword and vector scores are mixed, prompts) is done by looking at **dev** rows only. **Holdout** rows are scored once at the end of each week in which settings were tuned on dev, and are never used to choose a setting (week 2 tuned nothing: every setting was fixed before the first run, so the holdout is first scored in week 3); a result table always says which split it is for, and shows n per split. The split is assigned by `assign_splits`: within each group, a seeded shuffle (seed 42) of the sorted ids puts the first 30% (rounded, at least one) in the holdout, so it is reproducible and can't be hand-picked. Groups: for SQuAD (`build_squad_set.py`) source × answerable/unanswerable; for FastAPI (`evaluation/splits.py`) who wrote the question, each batch of questions split on its own so adding questions never moves an earlier one; `check_questions.py` verifies the FastAPI split. The edge-case rows are grouped by their tag instead, so each question kind lands in both piles (with only 2–7 rows per kind, a plain shuffle put all three chronology rows in the holdout, leaving none to look at while tuning).
- Results are also reported split by source (`squad_v2`, `hand-written`, `llm-written`; built: one table per group; FastAPI split by hand-written / llm-written) and by tag (built), so a difference between groups is visible. On SQuAD, the llm-written rows (ec-) are worked examples of hard cases, written after reading the passages, so they are never mixed into the comparison between SQuAD questions and my hand-written ones. On FastAPI, the llm-written rows are a regular test group written in my style; they are reported next to my questions, never pooled with them.

## 3. The ranked list

- The grader uses the **order of the list only**. Rank 1 is the first chunk. Any scores the search attaches are ignored.
- Each search returns a ranked list of up to **50 chunks**; anything past rank 50 is ignored. A shorter list is allowed.
- "Found in the top k" and MRR use only the **first 10** chunks.
- The text budget reads further down the list, up to rank 50, until the budget is used. Why: with small chunks, 10 chunks hold too little text to fill the budget (fifty 50-token chunks fill 2,000 tokens; ten of them hold only 500), and small-chunk methods would be unfairly limited — the very unfairness the budget is meant to remove. (Changed 2026-10-13 after Marina's review: "What if the chunks are really small?")
- When a search method gives two chunks the same score, the method itself must put them in a fixed order, so the same run always gives the same list. Built: ties go to the lower chunk id, which is file-name order, then start position.

## 4. When is a gold span hit (coverage)

Coverage is always measured on a **front part of the list**: the top k chunks, or the chunks that fit in the text budget (section 6). Never on the whole list at once.

**Coverage** of a gold span = the number of its characters that fall inside at least one of those chunks, divided by its length.
- Only chunks from the same file as the gold span count.
- If several chunks cover parts of the span, their parts are combined. A character covered by two chunks is counted once.

**The hit rule:** a gold span is **hit** when at least half of its characters are covered. Exactly half counts. In code this is done with whole numbers, no rounding: hit when `2 × covered_characters >= (end - start)`.

Example: gold at 147–165 (18 characters).
- Chunk 0–2000 covers all 18 → hit.
- Chunk 156–2156 covers 156–165 = 9 characters; 2 × 9 = 18 ≥ 18 → hit (exactly half).
- Chunk 160–2160 covers 160–165 = 5 characters; 2 × 5 = 10 < 18 → not a hit.

Why half and not "any overlap": a chunk that only touches the edge of the answer (like the last letters of a word) doesn't really give the LLM the answer. Why not all of it: a chunk that misses the last word of a long answer usually still gives the LLM enough. Half is a middle line. To show whether this choice changes the results, two more columns are defined: "fully covered" (every character covered; built, reported for the top 10) and "touched the answer at all" (at least one character covered; built, reported for the top 10).

**Known weakness of the half rule (Kanwal's example).** Characters are counted, not meaning. For "Is Normandy a country or city?" (answer "a region in France", 18 characters), a chunk holding only "in France" covers 9 of 18 and counts as a hit, yet misses "region", the word that answers. Only the answer judge checks meaning. The half rule stays the main rule because it treats every method the same; "fully covered" shows how often a hit is partial. Smaller chunks split answers more often, so when chunk sizes are compared, read "hit" together with "touched". On SQuAD the two nearly match (answers are tiny, median 14 characters; Marina's review, comment 14); they separate on long answers: a 480-character answer cut at character 150, with only the first chunk returned, is "touched" but not "half covered". The gap between them measures how often chunk boundaries cut through answers.

## 5. When is a question found (gold_mode)

A row can have more than one gold span. The row's `gold_mode` says what that means:

- `"any"` (the default when not written): the answer is in more than one place, and any one is enough. The question is **found** when at least one of its spans is hit.
- `"all"`: the question needs every span (for example, the facts are in one paragraph and the conclusion in another). The question is **found** only when every span is hit. **Copies inside "all" (AND across pieces, OR across copies; 2026-10-24).** A needed piece can be written in several places. In an "all" row, each span may carry a `piece` number; spans with the same number are copies of one piece, and finding any one copy is enough for that piece. The question is found when every piece has at least one copy hit. Example: K23 "Are tags used in Swagger UI?" needs piece 1 (tags are used by the docs UI; 2 copies) and piece 2 (the docs UI is Swagger UI; 3 copies), so any of the 6 combinations counts. **Every copy must be complete on its own**: a careful reader shown only that span must be able to get the piece from it (a span whose "They" refers to an earlier sentence is widened to include that sentence, or not used). Rows without piece numbers work as before (each span its own piece). For these rows the **share of pieces** hit (a piece counts when any of its copies is hit; 2 of 3 = 0.67) is reported, because "found 2 of 3" is different from "found 0 of 3". Built for the top 10 (column "pieces", 2026-10-24); an `"any"` row counts as 1 or 0, so the column is averaged over all answerable rows. Not built: the share at other k and at the budget.

Today fifteen rows use `"any"` (sq-007, sq-012, sq-013, sq-035, sq-039, hw-001, hw-006, hw-007, hw-011, hw-018, hw-019, ec-003, ec-009, ec-016, ec-018) and five use `"all"` (ec-007, ec-008, ec-011, ec-012, ec-013). Before 2026-10-24 a row couldn't say "for each needed passage, any one of its copies"; those rows listed the other copies in their note, and they are now marked as numbered pieces. The FastAPI set (fa-) adds many more, most "all" rows with piece numbers (counts: DATA_NOTES).

## 6. The numbers I measure

1. **Found in the top k**, for k = 1, 3, 5 and 10. A question counts as found at k if it is found (section 5) using only the chunks ranked 1 to k. Reported as four columns: the share of the n questions found at each k.

2. **Found within a fixed amount of text** (the text budget). Go down the list from rank 1, adding up each chunk's length in tokens, until the budget is used up (default 2,000 tokens) or the list (at most 50 chunks) runs out. A question counts as found if it is found using only the text inside the budget.
   - Each chunk's tokens are counted on its own text, `file_text[start:end]`, by itself. Nothing else counts toward the budget (no separators, no prompt).
   - If a chunk crosses the limit, only its first whole tokens that still fit are kept: the kept text is accepted only if it is an exact prefix of the chunk, and a token that splits a character (an emoji can be 2-3 tokens) is dropped.
   - Text that is repeated (overlapping chunks) counts every time it is sent (edge case 9).
   - Tokens are counted with the **generator's** tokenizer (the model that reads the chunks and writes the answer), because the budget means "how much the generator reads" and different models count the same text differently. If the generator's exact tokenizer isn't public, a named stand-in is used. One counter, named in the results, the same for every method. (This is a different counter from the embedding model's, which is used only to check that a chunk fits that model.)
   - The budget is a property of the reader, not of the corpus: a bigger corpus makes the search's job harder, which shows in the score, while the budget stays fixed. 2,000 tokens is a common default (the top 2–5 chunks of 500–1,000 tokens that real systems send), far larger than any answer here; it is meant to be a config setting per question type, with runs at a smaller and a larger budget to show whether the ranking of methods depends on it (a setting, `search.budget_tokens`, default 2,000; a budget per question type is not built).

   Why: five big chunks hold much more text than five small ones, so "top 5" is not a fair comparison between chunk sizes. The budget gives every method the same amount of reading.

3. **How high the first right chunk is (MRR).** For each question: the smallest k (from 1 to 10) at which the question is found. Score = 1 / that k: rank 1 → 1, rank 2 → 0.5, rank 3 → 0.33, and so on. Not found within 10 → 0. Then average over the n questions. For an `"all"` row this is the rank at which the last needed span gets hit.

Also reported, but not used to rank methods:
- **Fully covered**: same as found at k and at the budget, same gold_mode logic, but a span counts only when every one of its characters is covered. *Built for the top 10 only.*
- **Touched the answer at all**: same as found at k and at the budget, same gold_mode logic, but a span counts when at least one of its characters is covered. Built for the top 10.
- **Right file found**: at k = 1, 3, 5, 10. For an `"any"` row, at least one chunk comes from any gold file. For an `"all"` row, every gold file appears. This is the "document-level" score many published benchmarks use. *Not built yet.*
- **Cost and speed** per method, measured over every question searched (all rows, including unanswerable ones, since they are searched too): money per question, and search time as the median and the 99th percentile. Built: search time over the answerable questions searched (median with `statistics.median`; 99th percentile as the value at rank ceil(0.99 × n) of the sorted times); money is $0 today because every method is local. Not built: timing the unanswerable questions too, and money cost for API models. With under 100 questions the 99th percentile is close to the single slowest search, and I say so.
- **Baseline and ruler check.** Every method is compared with **BM25** (plain keyword search), the simplest method that reads the question (built: BM25 is a row in every table, and every other method gets its MRR gap to BM25 with a 95% paired bootstrap range, plus the better/worse count with the sign test). A **random-order** run (all chunks in a random order, seeded per question, ignoring the question; the top 10 are graded) is also graded, only as a check that the hit rule isn't too loose: it should score around 2% at 500-token chunks; if it scores high, the rule is too generous. Random is not a baseline, because everything beats it.

## 7. Edge cases

1. **The answer is cut between two chunks.** Their coverage is combined (section 4). If together they cover at least half, it's a hit.
   Example: answer at 1000–1100. Chunk A is 900–1040, chunk B is 1040–1200. Both in the top k → 100% → hit. Only A → 40% → not a hit.

2. **The answer is in more than one place, and any one is enough.** List every place with `gold_mode: "any"`. Finding any one is a hit.
   Example: hw-006 ("Are there fossils found of comb jellies, where?") lists four places in Ctenophora.txt.

3. **The question needs several passages.** List every needed span with `gold_mode: "all"` (section 5). List only the passages a careful reader really needs to answer with confidence. A passage that only hints at the answer is not listed.
   Example: paragraphs 1 and 2 give the facts, paragraph 3 gives the conclusion. All three are listed. If paragraph 3 is not returned, the question is not found, even with the other two.

4. **The answer is longer than one chunk.** Coverage is measured against the answer, so it can take two chunks to pass half (edge case 1).

5. **A chunk is bigger than the text budget.** Only the part inside the budget counts (section 6). If the answer sits past the limit, it is not a hit: the LLM would never read that part. Chunk sizes tested are kept under the budget so this stays rare.

6. **No answer in the documents.** Not scored for search (section 2); counted separately and graded at the answer step (PR #4 and PR #5).

7. **The answer word appears many times in the file.** Grading is by position, not by matching words, so a chunk that contains the same word in a different sentence is not a hit.
   Example: "Normandy" appears 23 times in Normans.txt. For sq-001 "To where did Ethelred flee?" (answer "Normandy"), only a chunk covering that particular sentence's "Normandy" counts.

8. **The same fact is written more than once.** When labeling, mark every copy, with `gold_mode: "any"`. A copy is any passage, in any file, from which a careful reader could answer the question with the same confidence; it doesn't need the same wording. Otherwise a search that finds another copy would be wrongly marked as a miss.
   Example: the St. Bartholomew's Day massacre is described twice in Huguenot.txt ("St. Bartholomew's" starts at characters 7362 and 27871).
   Another: hw-007 (the Commission's role) lists two places in European_Union_law.txt — "has the initiative to propose legislation" and "has a monopoly on initiating the legislative procedure".
   Grading by position solves edge case 7 but creates this case; grading by matching words would do the opposite. I grade by position and handle this case by labeling every copy.

9. **Chunks overlap, or the same chunk is returned twice.** Many methods make each chunk repeat the end of the previous one (for example 50 tokens), so a sentence on a cut still appears whole somewhere.
   - For coverage, shared characters are counted once (section 4).
   - For the text budget, text is counted as it is actually sent to the LLM, repeats included, because the LLM really reads it twice and it really costs tokens.
   - A repeated chunk doesn't change MRR: the question is found at the first rank where it's found.

10. **Damaged text.** Some files lost text when the dataset was made, for example maths formulas that didn't survive as plain text. Don't write questions whose answer sits in damaged text. If one turns up, label it unanswerable — an exception to group C in section 8, since the answer was there once but isn't readable now — and record why in the row's `note` field and in the decision log.
    Example: Prime_number.txt reads "testing whether n is a multiple of any integer between 2 and ." — the formula after "and" was dropped.

The next five are kinds of questions, not kinds of search results. They matter most for the answer step (PR #4 and PR #5), but the labeling decides whether the search step is graded fairly, so the rules are written now. Each has real examples in `questions_edgecases.jsonl` (ids `ec-...`).

**What tags are for.** A row can carry a `tags` list naming its kind (for example `["exclusion"]`). Tags don't change how a question is graded — the grader works exactly the same with or without them. They exist so results can be split by kind. One overall score hides where a method fails: "vector search: 70% found" could mean it handles plain lookups well and fails every exclusion question. Split by tag, that shows up, and it tells me which kind of question a method or a fix should target. At the answer step, tags also tell the answer grader what a good reply looks like (for example: for `false-premise`, a good reply corrects the question). Tags are optional: a plain lookup has none.

11. **Partly answerable** (tag `partly-answerable`). The files answer one part of the question and not the other. Mark the part that is answered as gold, and write in the `note` what is missing. For search grading it works like any `lookup` row. The ideal written answer gives the supported part and says clearly what the documents don't cover — it doesn't fill the gap from the LLM's own memory.
    Example: ec-001 "Who designed the Scottish Parliament building and how much did it cost to build?" — the designer (Enric Miralles) is in the file; the cost is in no file. Also hw-001 (Japan is covered; other Asian countries and "positive or negative" are not).

12. **False premise** (tag `false-premise`). The question assumes something the files contradict. There is no right text to find for what was asked, so it is labeled `unanswerable` (`gold: []`). The contradicting passage goes in the `note`, for the answer step. The ideal written answer corrects the premise.
    Example: ec-004 "When does the Rhine flow into the Mediterranean sea?" — Rhine.txt says it "empties into the North Sea". Also sq-028, where SQuAD asks about the second largest oil "producer" and the file only says "exporter".

13. **Conflicting facts** (tag `conflicting`). The files say two different things about the same fact. Mark every version with `gold_mode: "all"`: an answer built on only one version would be one-sided, so finding only one isn't enough. The ideal written answer reports both and, if the files explain the difference, says which one holds — and the row's `expected_answer` says exactly that, so the judge rewards it.
    Example: ec-007 "How many metro areas does Southern California have?" — the file says seven in one place and eight in another. ec-008 (the Rhine's length): about 1,230 km, a 1,320 km typo that spread, and 1,232 km confirmed.

14. **Exclusion** (tag `exclusion`). The question rules something out — a year, a country, a person, a place: "in the war, but not World War I", "apart from Japan", "other than the General Assembly Hall". The passage about the excluded thing shares most of the question's words, so the search is likely to bring it back first. Whether that passage is a trap or the answer depends on what the question does with the excluded thing. Three outcomes:
    - **The question asks about everything except the excluded thing, and the answer is somewhere else** → mark that other text as gold, like a normal `lookup`. The passage about the excluded thing is a trap and is not gold; the search only gets credit if it finds the right passage.
    - **The question asks about everything except the excluded thing, and the answer is in no file** → label it `unanswerable`. The passage about the excluded thing is a trap. The ideal written answer says the documents only cover the excluded thing; it doesn't pass that off as the answer.
    - **The question makes a claim about the excluded thing itself** ("did everyone take part but India?" claims India didn't) → the passage about the excluded thing is the evidence, so here it is the gold. The answer comes from checking the claim against it — often "no", because the text says the excluded thing did take part.
    Write the trap passage (first two outcomes) or the reasoning (third outcome) in the `note`.
    Examples:
    - Answer elsewhere — ec-009 "What happened at the Rhine in the World War, but not World War I?" The World War I passage (Rhineland occupied after Versailles) is the trap; the answer is the World War II passage (Arnhem, Remagen). Also ec-015, where the Scottish Parliament's other meeting places are in a different passage from the excluded General Assembly Hall.
    - Answer nowhere — ec-010 "Apart from Japan, how did other East Asian countries deal with the oil embargo?" No file says how any other East Asian country dealt with the embargo, so it is unanswerable; the Japan passage is the trap.
    - Claim about the excluded thing — ec-016 "Does the Rhine go through Switzerland, Germany and France but not the Netherlands?" The file says it "eventually empties into the North Sea in the Netherlands", so that passage is the gold and the answer is no. Same pattern: ec-017 (Rollo's men included Anglo-Danes from the English Danelaw) and ec-018 (Huguenots settled at the Cape of Good Hope).
    - Inside one sentence — ec-014: the same sentence names the excluded country (the Netherlands) and the answer (the UK and France). Finding it is easy; the test is whether the written answer uses the right part.

15. **Chronology / conclusion from a sequence** (tag `chronology`). Two forms count (2026-11-01): an old way replaced or deprecated by a new one, which one passage may state; or an answer concluded from events told in separate passages, where no single passage states the conclusion. A plain "do A, then B" does not count. Mark every passage needed for the conclusion with `gold_mode: "all"`. If one of them is missing, the LLM can't reach the conclusion, or reaches the wrong one.
    Example: ec-011 "Was the oil embargo still going on when 20% of gas stations in America had no fuel?" — one passage dates the gas-station report to late February 1974, another says the embargo ended in March 1974; the answer (yes) needs both. ec-013 "Where did the Scottish Parliament meet in 2001?" — needs both the temporary home and the date the permanent building opened; the tempting wrong answer is Holyrood.

16. **A case these rules don't settle.** Write it down in this file as an example with a note. Only turn it into a new rule if it keeps coming up.

## 8. How I label a question

1. **Search all the files for the answer**, not only the file the question seems to be about.

2. **Put the question in one of four groups:**
   - **A — answered.** One passage, or a set of passages, fully answers it → a `lookup` row with gold positions.
   - **B — half answered.** One part of the question is answered and another part isn't → split it into two questions, one A and one C. Split it when that gives two clean questions, rewording only as much as needed. When splitting would lose what the person really asked, keep it as one row tagged `partly-answerable`, with the answered part as gold and a `note` saying what is missing (edge case 11).
   - **C — not in the files.** A factual question on a topic the files cover, but the specific answer isn't there → an `unanswerable` row. Example: "Is crime in Fresno worse than other cities?" (Fresno is covered, a crime comparison isn't).
   - **D — opinion, or nothing to do with the files.** It asks for a judgment, or it is about something the files never mention, so no document could answer it → left out of this test set. Example: "Are the Normans more aggressive than the Vikings?"

3. **Mark the shortest text that fully answers the question.** Nothing extra: no leading or trailing spaces or punctuation (no final full stop). The one exception is a closing mark whose opening one is inside the marked text: a bracket, brace or quote mark, like "1,232 kilometres (766 miles)", and in Markdown a closing backtick, `*` or `_`, or the `>` of an HTML tag, like "Step 1: import `FastAPI`" (2026-10-24, for the FastAPI pages); a `%` right after a digit ("300%") is part of the number. Use the smallest phrase that still answers on its own; use a full sentence only when the phrase alone wouldn't. Why: if I mark six sentences but the answer is in two, a chunk holding just those two can fall under half and be wrongly counted as a miss.
   **List answers: one span per item.** When the answer is a list of separate facts (several reasons, roles, places), mark each item as its own span instead of one long span, and set the mode by what the question needs: `any` if one item already answers it, `all` if a complete answer needs every item. Then a chunk holding one item covers that whole span instead of a small fraction of a long one, and for `all` rows the share-of-pieces column (section 5) shows the share of items found (1 of 4 = 0.25), which is "incomplete but not wrong". Example: hw-016 "Why do Australian families prefer private schools?" is stored today as one 481-character span; split, it would be four spans (prestige and the "old school tie"; better facilities; higher-paid teachers; the belief in a better education). Every span counts equally — weighting items by importance ("graded relevance", as in nDCG) was considered and not used: it adds subjective labeling and wouldn't change conclusions at this size; the judge's "partly" grade covers incomplete answers. Applies to the FastAPI questions and any later ones; the existing rows stay as they are (labeling closed 2026-10-13).

4. **Mark every copy** if the answer appears more than once (edge case 8).

5. **Fill in the row:**
   - `id` — `sq-NNN` for SQuAD rows (in `questions.jsonl`), `hw-NNN` for my hand-written rows (in `questions_handwritten.jsonl`), `ec-NNN` for worked edge-case examples written by an LLM after reading the passages (in `questions_edgecases.jsonl`), `fa-NNN` for FastAPI rows (in `evaluation/fastapi/questions.jsonl`). Numbers continue from the last one in that file.
   - `question` — exactly as asked, character for character (some SQuAD questions end with a space; that's kept). For a split question (group B), the reworded version; obvious spelling mistakes in hand-written questions may be corrected.
   - `type` — `lookup` or `unanswerable`.
   - `source` — `squad_v2`, `hand-written` or `llm-written`.
   - `split` — `dev` or `holdout` (section 2); assigned by the seeded rule, never by hand.
   - `tags` — optional list, for the question kinds in edge cases 11–15, and `confirmation` for a question that states a claim and asks the reader to confirm or deny it (its expected answer opens with Yes or No).
   - `kind` — what the question asks for (fact, exact term, how-to, why, yes/no, list, comparison, chained); on FastAPI rows (`fa-NNN`, in `evaluation/fastapi/questions.jsonl`), proposed by Claude and confirmed by Kanwal.
   - `gold` — list of `{doc, start, end}`; empty for unanswerable. When a row has more than one span, each span also stores its own `text` (exactly `file_text[start:end]`), because different copies are worded differently.
   - `gold_mode` — written only when the row has more than one span.
   - `reference_answer` — the **evidence**: the text of the first span, exactly as it appears in the file; `"NOT IN CORPUS"` for unanswerable. Used to check the positions, not to grade written answers.
   - `expected_answer` — **what a correct written answer says**, in plain words. This is what the answer judge compares against (PR #5). Often it isn't the same as the evidence text: for "Is Normandy a country or city?" the evidence is "a region in France", the expected answer is "Neither. Normandy is a region in France." Rules by kind:
     - plain lookup: the answer (for SQuAD rows, SQuAD's own answer);
     - unanswerable: "The documents don't say." — or more specific when it helps, for example naming the trap passage the documents do contain;
     - partly answerable: the answered part, then what the documents don't cover;
     - false premise: correct the premise ("It doesn't. The documents say the Rhine empties into the North Sea.");
     - conflicting facts: state every version ("The documents disagree: one passage says seven, another says eight."), so the judge rewards an answer that reports the conflict and penalises one that picks a side;
     - exclusion with a claim about the excluded thing: yes/no plus the fact ("No. Rollo's men included Anglo-Danes from the English Danelaw.").
   - `note` — optional, plain text: why a label was changed or is unusual.
   - `persona` — optional, on generated rows only: who the question writer wrote the question as.

6. **Check every row with a script** (`evaluation/check_questions.py` does all of the following, plus the loading checks in section 1). Read each file with `open(path, encoding="utf-8", newline="")` (no line-ending translation) and confirm it contains no `\r` character. Then confirm `text[start:end]` equals the span's `text` if it has one, otherwise the `reference_answer`. They must match exactly.

7. **Consistency check.** A week or more later, re-label 10 random questions without looking at the saved labels. A question counts as "the same" when it lands in the same group, and — for answered ones — every new span is a hit (section 4) against a saved span and every saved span is a hit against a new span. Report it as x out of 10.

**Borrowed labels** (for example from SQuAD): keep their answer text as given — a few SQuAD answers end with punctuation, and rule 3 applies only to labels I write. But when a borrowed label looks wrong after checking, fix it and write down why (as done for sq-045), rather than keep it or quietly drop it.

Known limit: SQuAD marks one place per answer, and I have not searched the 40 answerable SQuAD rows for other copies inside the 20 question articles (edge case 8); the 12 distractor articles were checked and have none. So a search that finds a different copy of a SQuAD answer can be graded as a miss. Safeguard: whenever a SQuAD question is graded "not found" but its answer text appears in a returned chunk, I check that case by hand; a real copy gets added as a span with `gold_mode: "any"`.

Example rows:

```json
{"id": "hw-013", "question": "Is Normandy a country or city?", "type": "lookup", "source": "hand-written", "gold": [{"doc": "Normans.txt", "start": 147, "end": 165}], "reference_answer": "a region in France", "expected_answer": "Neither. Normandy is a region in France."}
{"id": "hw-012", "question": "Did the restaurant Normans diner come from Normans or Normandy?", "type": "unanswerable", "source": "hand-written", "gold": [], "reference_answer": "NOT IN CORPUS", "expected_answer": "The documents don't mention a Normans diner."}
```

## 9. Built and not built yet (keep this list exact)

As of 2026-11-10. Every code change updates this list in the same commit.

**Built and tested** (`evaluation/grader.py`, `chunker.py`, `parse.py`, `search.py`, `tokens.py`, `splits.py`, `run.py`, `answers.py`, `label.py`, `judge.py`, `answer_scores.py`, `pool.py`, `site.py`, `readme_charts.py`, `config.py`, `full.py`, `confirmation.py` and the question writer in `evaluation/writer/`; tests in `tests/`):
- covered characters, the half rule, fully covered (section 4)
- margins of error: every method against BM25 per table (win count with the sign test, and the MRR gap with its 95% paired bootstrap range, `paired_bootstrap`); the recommendation per group across every chunking × method (`recommend`: ranked by the budget score, tied = bootstrap range of the gap to the best includes 0; best score recommended, tied setups at least twice as fast in every timed round listed as cheaper alternatives; since 2026-11-10 a tied setup at least `report.speed_wins_times` (2) times faster in every timed round, whose slowest round beats the best's fastest and which saves at least `report.speed_wins_ms` (500) ms per question, is recommended instead, and REPORT.md names the setup the score alone picked), saved as recommendation.csv; a plain-language REPORT.md per run (`write_report`); SQuAD shown as a grading check with no recommendation (`GRADING_CHECK`, Marina, PR #3)
- the question writer (`evaluation/writer/`), which writes a test set with answer positions for a documents folder in `evaluation/<name>/docs` with a reader profile in `evaluation/writer/settings.py` (FastAPI and SQuAD have one); paid, and every model call is recorded in a local trace file. **Questions answered from one page work:** the latest full build produced 97 of the 105 questions targeted; an independent review found 79% usable (rows answered from one file: 90%). They are scored as their own local group (`run.py --corpus fastapi-written`), with their own recommendation shown separately; they do not feed the recommendations of the hand-written and LLM-written FastAPI groups. **Questions needing several pages** are built (`plan.py`, `compose.py`, `final_check.py`) but stay below the 70% bar (open questions 31-56% usable, comparison questions 18-63% across reviews 1-5), so none is in the scored set. Not produced: chronology, conflicting. Its plain-Python parts are unit-tested and its model path is tested on fake replies; those model-path tests run only in the writer environment (`requirements-writer.txt`, which now also holds the search libraries pooling needs) and are skipped in CI. Install it at a short folder path on Windows: some library file names exceed Windows' 260-character path limit otherwise. Run-by-run figures: DECISIONS.
- the answer step (`evaluation/answers.py`): for every question and every compared setup (3 chunkings x BM25 / bge-small / hybrid), the passages within the text budget (2,000 tokens of passage text) go to one fixed writer (gpt-4o-mini-2024-07-18, temperature 0, prompt `prompts/answer_v1.txt`) and its answer is saved with its passages, tokens, cost (counted in Python) and a trace of the call; a failed or cut-off call is kept and counted. Tested on fake replies. Run once on the FastAPI dev questions (675 answers, `results/answers/`, local); graded by the judge below.
- the hand-label sample and page (`evaluation/label.py`, `label_page.html`): 60 answers, every trap question (no answer in the documents, false premise, partly answered, exclusion) and the rest drawn with a fixed seed, setups dealt out evenly, shown blind; labels on the rubric of section 10 saved to `evaluation/fastapi/answer_labels.jsonl`. The labels are given (2026-11-09): final labels faithful 44 yes / 16 no, correct 32 / partly 16 / wrong 12. The file keeps one line per click; the first label saved for each answer is the independent human label; later lines are the labels after the check (on items 1 and 5 Kanwal re-clicked after discussing the quotes with Claude; on the others Claude typed them at his instruction, marked `saved_by`).
- a hold-out sample for the judge (`label.py --set holdout`, 2026-11-10): 20 answers none of the 60 are, 10 to dev questions the 60 never used (all normal questions, since the 60 hold every trap question) and 10 trap questions answered by a different setup with a new answer text; drawn with a fixed seed into `evaluation/fastapi/answer_holdout_sample.jsonl`, labeled on the same blind page into `answer_holdout_labels.jsonl` (labeled by Kanwal, checked and committed 2026-11-10; faithful agreement 20 of 20, correct 16 of 20, results/2026-11-10_150001_judge_holdout). The comparison (`evaluation/holdout.py`), tested on made-up data, matches each answer to the judge's verdict in the answer-scores run by question and setup, reports agreement and catch and pass rates with 95% Wilson ranges, all 20 and per half, and refuses to run until all 20 labels exist and the labels file is committed with no change since
- search speed over repeated rounds (`time_searches`): one warm-up round discarded, then 5 timed rounds (`SPEED_ROUNDS`), median per round, fastest and slowest round reported; rerank, which takes seconds per question on a CPU, is timed in one round after a warm-up call (`time_once`, `SLOW`), and that round's lists are the ones graded
- the Markdown parser's generic cases: ``` and ~~~ fences of any length (an inner fence with a language never closes a block), headings only as `#` + space at most 3 spaces in, boxes holding code; files no parser reads are counted and reported in the console and REPORT.md (`unreadable`)
- the questions the recommended setup missed, listed per group in REPORT.md with their wording, kind, where the answer sits and its files (Marina, PR #4; 2026-11-10); `per_question.csv` carries each question's wording and answer files
- the checker: the start and end of marked text (rule 8.3), piece numbers, evidence spans, and the FastAPI split against the seeded rule (`evaluation/splits.py`)
- word overlap for SQuAD and FastAPI, with the FastAPI `paraphrase` rows reported separately (`word_overlap.py`)
- the share of needed pieces found in the top 10 for every answerable row (`share_found`, `share_at_k`; column "pieces"; section 5)
- found with `any` / `all`, capitals in `gold_mode` ignored; copies inside `all` via `piece` numbers (section 5)
- found in the top 1, 3, 5, 10 and MRR from the first 10 (section 6); fully covered in the top 10
- unanswerable rows skipped for search and counted per group and per tag; the run stops if one reaches the search scores
- the run command: dev split by default, one table per source group with n, random / BM25 / bge-small / hybrid / rerank on the same chunks (ties broken by chunk id), results saved to `results/`
- re-ranking (`RerankSearch`, method `rerank`): hybrid's top 20 (`search.rerank_candidates`) reordered by a local cross-encoder that reads the question with each chunk (raw scores; equal scores by chunk id), followed by the rest of hybrid's list unchanged, so the grader sees one full ranked list as for every method. Model BAAI/bge-reranker-base pinned to revision 2cfc18c9415c912f9d8155881c133215df768a70 (reads at most 512 tokens per pair, so the end of a 500-token chunk can be cut); BAAI/bge-reranker-v2-m3 at 953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e as a setting (`search.rerank_model`, about 3x slower). Cost $0 (local). Not in the answer step's compared setups yet. Not built: JEV as a re-ranker.
- the chunker: up to 500 tokens counted with bge-small's tokenizer, 10% overlap, cuts only between words (2026-10-21), exact positions checked, 512-token fit check
- an invalid chunk or an empty answer key stops the run (sections 1 and 4)
- parsers (`evaluation/parse.py`): plain text and Markdown into typed elements (heading, paragraph, code, list, table, box) with exact positions
- in the grader and the run command: "touched" (`is_touched`), the text budget (`within_budget`, `found_within_budget`; tokens counted with gpt-4o-mini's tokenizer via `evaluation/tokens.py`, cut after the last whole token that still fits, checked as an exact prefix), and where the answer sits (`answer_location`: the parser element type holding most of each span; "mixed" across types)
- structure chunking (`chunk_structure`): sections by heading (each unit its own section in a file without headings), units never split, packed up to the size limit
- the run command over all corpora with questions and three chunkings (500 tokens, 200 tokens, structure); results split by group (FastAPI by who wrote the question: hand-written / llm-written), by answer shape (one place / several pieces), by where the answer sits, by question kind and by tag (a question with two tags is in both tag tables; groups under 5 questions shown as "too few to compare"); each method compared with BM25 question by question (better / worse, sign test); search time per question (median, 99th percentile)
- grading the written answers: `evaluation/judge.py` is built (two calls per answer with the prompts `prompts/judge_faithful_v1.txt` and `prompts/judge_correct_v2.txt`; faithful derived in Python from the claim verdicts and their quotes; 3 runs per answer, majority; agreement, recall on unfaithful and Cohen's kappa against the final, independent and never-changed labels, per trap / other group) and was run on all 60 labels with Gemini 4 Argon and Claude Sonnet 5.5 (2026-11-09; results in DECISIONS). With the v2 correct prompt (which adds the two rubric lines of section 10) both pass the bars on the final labels. Judge chosen: Gemini 4 Argon (2026-11-09). Answer scores per setup: `evaluation/answer_scores.py` is built and was run on all 675 FastAPI dev answers (one judgment per answer; a random 10% judged a second time, matching 99% on both checks; good = faithful and correct; setups compared with the paired bootstrap; results in DECISIONS). Judgments per answer (`answer_scores.py --judge-runs`, config `judge.runs`): 1 plus the repeat check (the default) or 3 with the majority, the report showing how often all 3 agree. Each verdict is appended to `verdicts.jsonl` as it arrives; a line a crash cut off is not counted, and that answer is judged again on `--resume`.
- the config file (`evaluation/config.py`, `config.example.toml`; `python -m evaluation.run --config <file>`): names the documents folder, an optional questions file and every search setting (chunkings, methods, `ks`, the budget); missing settings take today's values, unknown or bad ones are rejected with a plain message; a user's questions file is checked by the rules of `check_questions.py` before scoring; without `--config` the run is unchanged (identical numbers, 2026-11-09)
- fast and full mode (`python -m evaluation.run --config <file> --mode fast|full`, `evaluation/full.py`): fast is retrieval only; full adds answers for every question x compared setup and the judge, into one results folder and one REPORT.md, after printing the estimated cost and refusing unless `spending.budget_usd` covers it; verdicts saved as they arrive and the answers when the writing step ends (also when an account refusal stops it), account refusals stop at once, `--resume` pays only for what is missing (also after a crash: the folder is marked resumable before any paid step)
- the winning-configuration file: `winning_config.toml` in the results folder of a config run, the input config with search narrowed to the recommended chunking + method (picked by the existing rule on all answerable questions together when there are several groups, or on `report.pick_group`; each group's own pick listed), its score, the margin-of-error verdict and the results folder as comments; fed back in, it runs
- the wording gate for several-page comparison questions (`evaluation/writer/wording.py`, wired in `compose.check_row`): JEV answers 3 yes/no angles for "gives away its options" and 1, chosen by measurement on 45 blind-labeled questions, for "asks two questions in one"; more than half yes rejects, more than half no clears, a tie or missing replies is undecided and also rejects under its own reason; a kept row's note and the trace hold every angle's answer. Measured (2026-11-09): "gives away its options" agreed with the reviews on 18 of 19 reviewed questions; the single "two questions in one" referee on 14 of 15, and on 45 fresh blind-labeled questions it caught 8 of 8 and wrongly rejected 3 of 37; results in DECISIONS. A tagged confirmation question whose tag JEV did not answer is rejected under its own reason, so its stricter key checks are never skipped unseen
- confirmation questions (2026-11-09, tested on fake replies only; no paid run yet): the same JEV call asks one more yes/no question (`prompts/wording_confirmation_v1.txt`); yes tags a kept comparison `confirmation` and never rejects. A tagged row is kept only if its key passes (`compose.confirmation_key`): at least two pieces in an "all" key, each with a span equal to the file's text; an expected answer opening with Yes or No; and for a No, a span Sonnet says contradicts the claim (`prompts/compose_contradicts_claim_v1.txt`), its quoted words checked in Python to be in that span. Otherwise the row is rejected under its own counted reason. REPORT.md shows each group's confirmation questions as Yes / No (a group too small for its own section gets the line too); Yes or No is read from the answer's first word ("No-one" and "Yes/no" do not count), with a warning when all are the same; the per-tag tables show their search scores. The checker exam (`evaluation/writer/exam.py`) scores the gate, tag included, on the local exam files per label and per part (reviews 1-3, cmp4); built and tested on fake replies, not run
- the results page: `evaluation/site.py` builds one static `site/index.html` from results folders (every number read from the files, each table naming its source); `.github/workflows/pages.yml` deploys it on manual dispatch once the repo is public
- the README's two charts: `evaluation/readme_charts.py` writes `site/charts/search.svg` (per FastAPI question group, the recommended setup against BM25 at 500-token chunks, with the paired-bootstrap range of the gap) and `site/charts/answers.svg` (good answers per setup), reading the results folders with `site.py`'s readers
- pooling (`evaluation/pool.py`), tried on samples of generated several-page questions (2026-11-09) and tested on real files (2026-11-10): it judges every passage the nine setups hand over that lacks a needed piece and writes the found places into a pooled key next to the questions file (`<name>_pooled.jsonl`). One command runs both steps (`python -m evaluation.pool all`, writer environment). A place the judge accepts is also added at every other place in the documents (any file) holding exactly the same text, character for character, unless the key already holds or overlaps it; a place that would overlap one in the key is not added (section 8's no-overlap rule); the row's note names each added place and its origin (`pooled: judged` or `pooled: same text as <doc>@<start>`). The run command grades with a pooled key when it matches its questions file (the same ids, question texts and other fields, every original place kept, every row passing the checker's rules), names it in the console and REPORT.md with the number of places pooling added, and refuses a pooled key that does not match, saying why; `--no-pooled` or config `report.use_pooled = false` turns this off. Tested on fake replies; no scored question file has a pooled key yet, so no score changed (2026-11-10).

**Not built yet** (defined above; most needed once chunk sizes differ, Oct 27):
- fully covered and touched at k other than 10 and at the budget
- the share of pieces at k other than 10 and at the budget (section 5)
- "right file found"; money cost for API models (all methods are local today, $0) (section 6)
- time limit and failure count per method (section 2)
- the budget as a config setting per question type, and runs at a smaller and a larger budget (section 6)
- the question-writer settings of the config file are loaded and checked but not used by the writer yet (it still uses its own constants)
- picking the winner on the answer score (needs a tie rule; full mode picks on the search score and shows the answer scores beside it)
- timing the unanswerable questions (speed is measured on the answerable ones; section 6)
- the wording gate for the one-page comparison recipe (`mark.build_row`); comparison questions in the scored sets (a fresh sample through the gate and pooling reviewed 5 of 8 usable on 2026-11-09, below the 70% bar)
- the confirmation tag and checks on a real run, and the checker exam run for real (both paid); pooling of missing copies for confirmation questions; the confirmation tag outside comparison questions
- the judge run with Gemini 3.8 Flash (Google overloaded on 2026-11-09)
- pooling: pooling the checked FastAPI and SQuAD sets (paid), and a check of the pooling judge's yes and no answers against a person's (review 5 found one place it accepted that is not a copy, which the identical-text rule then copied to every identical place)
- the run command repeating the loading checks of section 1 for the built-in corpora (today `check_questions.py` does them; a config run's own questions file is checked with the same rules before scoring)
- JEV as a re-ranker (paid), compared with the local re-ranker; rerank among the answer step's compared setups (`answers.SEARCHES`)

## 10. Still open

- **Tokenizer** for the text budget: settled, gpt-4o-mini's (tiktoken o200k_base), named in every results file.
- **MRR for `"all"` rows** — defined above as 1 / the rank at which the last needed span gets hit ("how far down must the reader go before it has every piece"). Alternatives considered: the sum of each piece's 1/rank rewards needing more pieces and can exceed 1; the product makes every multi-piece question score low whatever the method; the average of each piece's 1/rank is a reasonable partial-credit option. Re-check if multi-passage questions become a real share of a corpus (HotpotQA was dropped in Marina's revised timeline; re-check now that multi-piece questions are a real share of the FastAPI set). Changing it means editing one function and re-running the one command — results are always regenerated, never edited by hand.
- **Answer grading** (step 2) — built in the combined PR #4 and #5: answers generated, 60 hand-labeled, the LLM judge (Gemini 4 Argon) checked against them, answer scores per setup. Marina: "judge rubric comes later". Rubric (used for the 60 labels): faithful yes/no (does the answer only say what the chunks say), and correct / partly / wrong against `expected_answer`. Supported (2026-11-09): a statement is supported if a careful reader could get it from the passages shown without outside knowledge, also by combining passages or applying a general statement to a case the passages themselves name; every passage shown counts, not only the ones the answer cites. Faithful checks only what the answer claims: an answer that says "the passages don't say why X" when X is a false premise is faithful if that is true of the passages, and the failure to correct the premise is graded under correct (2026-11-09). Correct vs partly (2026-11-08): missing a side remark of the key (for example a qualifier on the part the documents don't cover) is still correct; missing a step the reader needs to actually do what was asked is partly; a key detail that is in none of the passages handed to the writer is not held against the answer. Two lines of the labeling page, used for all 60 labels but missing here until 2026-11-09 (and from the judge's v1 correct prompt; v2 has them): an answer that gives the key's answer plus a wrong extra claim is partly; if the key has an answer but the answer says the passages don't answer it, it is wrong (it may still be faithful, since search did not hand over the right text). The judge is trusted only after it is checked against my own hand labels, and plain agreement is not enough: if 90% of answers are faithful, a judge that calls everything faithful agrees with me 90% of the time and catches none of the bad ones. So alongside the agreement rate I report **recall on unfaithful** (of the answers I marked unfaithful, how many did the judge also flag?) and **Cohen's kappa** (agreement after removing what luck alone would give). The 80% bar applies to agreement; a low recall on unfaithful fails the judge even if agreement is high. (Marina's review, comment 4.) The ~60 answers I hand-label are chosen so that the rows most likely to produce unfaithful answers (unanswerable, partly answerable, false premise, exclusion traps) are over-represented; otherwise almost every answer is faithful and there is nothing to measure recall on.
