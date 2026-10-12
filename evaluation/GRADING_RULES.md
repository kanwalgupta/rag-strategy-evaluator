# Grading rules — what counts as a hit (DRAFT, written for Kanwal to edit in his own words)

These are the rules the scorer follows. Someone else should be able to apply them to a ranked list of retrieved chunks and get the same answers I would.

## What the scorer sees
- A test question with its gold: one or more spans, each `doc` + `start` + `end` (character positions inside the document file), plus a reference answer.
- A strategy's output for that question: a ranked list of chunks. Each chunk is a slice of a document file with a known `doc` + `start` + `end`.
The scorer never reads the words. It compares character ranges.

## Metric 1 — hit within the top k (k = 1, 3, 5, 10)
A question is a hit at k if any chunk in the first k results is a hit (see rule below). Reported as four columns; k is part of the analysis, not an assumption.

## Metric 2 — hit within a fixed text budget (used when chunk sizes differ)
Read the ranked chunks in order, counting tokens, until the budget is used (default 2,000 tokens; configurable per question type). A question is a hit if any chunk read within the budget is a hit. This makes strategies with big chunks and small chunks comparable: same amount of text examined. Report at the default budget; sanity-check at a smaller and a larger budget.

## Metric 3 — rank score (MRR)
Score = 1 / (rank of the first hit); 0 if no hit within the list. Averaged over questions.

## Also reported, not graded
Cost per query and latency p50/p99 per strategy. Document-level hit (the gold document appears in the results) alongside span-level hit, for comparability with published benchmarks.

## The hit rule
A chunk is a **hit** if it covers at least **50%** of the gold span's characters. "Any overlap" is also reported as a secondary column.

## Edge cases (decided)
1. Gold span split across two retrieved chunks (the cut landed mid-answer): count the **union** of the retrieved chunks' coverage. If together they cover ≥50% — hit.
2. Two different passages both contain the answer: either one counts. Where known, both are listed in `gold`.
3. Gold span longer than a chunk: coverage is measured against the span; it may take two chunks to reach 50%.
4. A chunk bigger than the text budget: only the part inside the budget counts. Chunk sizes tested are kept under the budget.
5. Multi-source questions (several gold spans): retrieval recall = fraction of gold spans hit; plus a **full-hit rate** (all spans hit). Whether a partial retrieval still gives a usable answer is judged at the answer level, not here.
6. **Unanswerable questions** (`gold: []`): retrieval always returns something, so there is no right chunk. They are set aside for retrieval scoring and scored at the answer stage, where the correct output is "not in the documents". Their count is reported separately.
7. Gold for multi-passage / multi-hop questions = the minimal set of passages a careful reader needs to answer with confidence. Passages that only hint are not gold.
8. If a case comes up that these rules don't settle, it gets added here as a labeled example with a note — not as a new rule unless it recurs.

## Labeling guide (how a row is built)
- Gold = the shortest passage that fully answers the question; mark its start/end characters in the document file.
- Reference answer = the answer in plain words (for SQuAD rows, SQuAD's answer text).
- Type tag from the taxonomy (lookup, unanswerable this week; comparison, multi-hop, etc. later). Source tag (squad_v2, hand-written, llm-reworded, …).
- Hand-check: after any generation, open 3+ rows, read `text[start:end]`, confirm it equals the reference.
- Consistency: re-label 10 random questions a week later without looking; record how many spans match.

## Not this week
The answer-grading rubric (faithfulness yes/no; correctness correct/partial/wrong) is a week-6 deliverable — Marina: "judge rubric comes later."
