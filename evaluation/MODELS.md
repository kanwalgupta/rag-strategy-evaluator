# How each model is used

The architecture diagrams show *what* each model does. This page shows *how*: the prompt or setting, the technique, the
criteria it judges by, how it was tested, what it cost, and what didn't work. Every prompt is a versioned file in
[`prompts/`](../prompts) (a changed prompt gets a new file, never an edit), the search, answer and judge models are
settings in the config file (the question writer's are constants at the top of its modules), and every paid call is
traced. **No model computes a score**: models write or judge text, and Python does the arithmetic.

| Step | Model | Job | Runs |
|---|---|---|---|
| 2 Search | bge-small-en-v1.5 | search by meaning | local, free |
| 2 Search | bge-reranker-base | reorder hybrid's top 20 | local, free |
| 3 Grade | tiktoken o200k_base | count the 2,000-token budget | local, free |
| 5 Answer | gpt-4o-mini | write an answer from each setup's passages | OpenAI, paid |
| 5 Judge | Gemini 4 Argon | judge each answer: faithful? correct? | Google, paid |
| 0 Question writer | gpt-6-luna, gpt-6.1-sol | read sections; write questions | OpenAI, paid |
| 0 Question writer | JEV | first filter: could this section hold the answer? | TypeSafe AI, paid |
| 0 Question writer | Claude Sonnet 5.5 | mark the answer places, quote the exact words | Anthropic, paid |

## Step 2: search

**bge-small-en-v1.5 (BAAI), search by meaning.**
- **Technique.** Chunks and questions become vectors of length 1; the score is cosine similarity. Questions get the
  model's own query instruction ("Represent this sentence for searching relevant passages: "), as its authors advise.
- **Why.** Free, runs on a CPU, pinned to one version so runs repeat.
- **Limit.** It reads about 512 tokens, which is why chunk sizes stop at 500.

**Hybrid search.**
- **Technique.** BM25 and bge-small lists are merged by reciprocal rank fusion with k = 60 (Cormack, Clarke and Büttcher,
  2009), each list with an equal say. It uses ranks only, since BM25 and cosine scores are on different scales.

**bge-reranker-base (BAAI), re-ranking.**
- **Technique.** Hybrid's top 20 chunks are re-read together with the question, one pair at a time, and reordered.
- **Result.** Clearly better than hybrid only once (LLM-written questions, 500-token chunks: 67% to 77%), at about 7 s
  per question against 22 ms for hybrid at the same chunk size (final run, results/2026-11-16_210400_dev). So the speed rule never recommends it.
- **Considered.** bge-reranker-v2-m3 (a setting) is 3-4x slower on a CPU.

## Step 3: grade

**tiktoken o200k_base.** Counts tokens for the text budget. It is gpt-4o-mini's own tokenizer, so "2,000 tokens" means
what the answer writer actually reads. Free and offline.

## Step 5: answers and the judge (full mode)

**gpt-4o-mini-2024-07-18, the answer writer.**
- **Settings.** Temperature 0, at most 700 tokens, one fixed prompt ([`answer_v1.txt`](../prompts/answer_v1.txt)). One
  writer for every setup, so the only thing that changes between answers is the search.
- **Technique.** Seven rules: use only the passages; cite a passage after every statement ([2]); answer the part that is
  covered and say plainly which part isn't; say so when the passages don't answer; correct a wrong assumption; give each
  version when passages disagree; be brief.
- **Result.** 675 answers (75 questions x 9 setups) for $0.28.
- **What didn't work.** 167 of the 675 answers still add facts that aren't in their passages, across many questions: a
  property of the writer, not of a setup. The judge's "faithful" check is what catches them.

**Gemini 4 Argon, the judge.**
- **Two separate calls per answer**, each a versioned prompt.
  - *Faithful* ([`judge_faithful_v1.txt`](../prompts/judge_faithful_v1.txt)). Split the answer into its claims; judge
    each one as SUPPORTED, NOT GIVEN or CONTRADICTED, reasoning before the verdict; copy the supporting words character
    for character. **Python then checks that each quote really is in the passages**, and derives "faithful" from the
    claim verdicts itself.
  - *Correct* ([`judge_correct_v2.txt`](../prompts/judge_correct_v2.txt)). List the key's points; for each, say whether
    the answer gives it, whether the passages state it, and whether a reader needs it; then grade correct / partly /
    wrong by written rules (extra detail is fine; a key detail the writer never saw isn't held against it; a wrong
    assumption left uncorrected is wrong).
- **The careful-reader standard.** Both prompts judge as "a smart, careful reader with the general background the
  documents expect of their audience"; the faithful prompt adds that this reader never fills a gap from experience. The
  audience is a setting (`judge.audience`).
- **How it was chosen.** Two candidates ran the same prompts on my 60 hand-labeled answers, 3 judgments each with the
  majority counting: Gemini 4 Argon and Claude Sonnet 5.5. Both passed every bar, and both come from a different company
  than the answer writer (a rule set on Oct 21). Argon was chosen because it also comes from a different company than the
  model that marked the keys (Claude), since studies find models favour their own family; it agreed best with the 25
  labels I never changed (faithful 96% against 88%); and it repeated its own verdict more often (93% against 85%). Sonnet
  was slightly better on correct (92% against 88%). A third candidate, the cheaper Gemini 3.8 Flash, could not be tested
  because Google's service was overloaded.
- **Result.** On the 60: faithful 93%, correct 88%. On 20 new labels frozen before its verdicts were seen: faithful 20 of
  20, correct 16 of 20. 10% of answers judged twice: the same 99% of the time. Judging all 675 answers cost $16.63.
- **What didn't work.** The first correct prompt agreed only 77%; two lines from the labeling rubric took v2 to 88%. The
  judge is still lenient on correctness: it called 3 of the 6 answers I graded "partly correct" fully correct.

## Step 0: the question writer (optional)

For users who have documents but no test questions. It writes questions with answer keys (file + character span) in the
style of a reader profile. Built on RAGAS through a custom connector, since RAGAS's own connector broke on every answer
that held a code block.

**gpt-6-luna and gpt-6.1-sol, reading and writing.**
- **Technique.** luna reads every section and notes what it holds; sol writes the questions **passage first**: a section
  is chosen, then a question is written that this section answers, so the answer place is known by construction. 19
  question kinds (fact, how-to, list, comparison, yes/no, chained, unanswerable, false premise and others), lengths
  drawn to match a person's questions (about 12 words).
- **Why.** Picked after research (2026-10-31): the writer and the judge decide the accuracy of the keys, and this is a
  one-time cost per document set.

**JEV (TypeSafe AI), the first filter.**
- **The problem.** A question's answer can sit in more than one place, and every copy must be found. Checking every
  section for every question is 59 x 870 = about 51,000 checks: too many for a careful, costly judge.
- **Technique.** JEV scores each section for a question ([`jev_helps_v1.txt`](../prompts/jev_helps_v1.txt)). My three
  bands decide what happens next: below 0.7 dropped; 0.7 to 0.9 Sonnet decides; 0.9 and above kept, with Sonnet still
  finding the exact words. At most 40 sections per question reach Sonnet. JEV writes nothing; it only decides what Sonnet
  reads. To prove an answer is *not* in the documents, a looser 0.3 line is used and Sonnet always reads at least the
  best 3 sections, so "not in the documents" is never JEV's word alone.
- **Result.** On the dev keys, the 0.7 line keeps 93% of the known answer places. The first full scan took 4
  minutes for all 51,000 checks, about $1.25 at a price not yet confirmed.
- **Also used for** the wording gate: catching "two questions in one" (8 of 8 caught, 3 of 37 good questions wrongly
  rejected).
- **What didn't work.** Asked whether a section answers fully, partly or not at all, JEV caught only 6 of 19 cases with
  one piece removed, so judging completeness stays with Sonnet. Its first runs used a synchronous client: 81 minutes;
  the asynchronous client cut a larger run to 6.4.

**Claude Sonnet 5.5, marking the answer places.**
- **Technique.** Reads the sections JEV passed and quotes the exact answer words. Further checks, each a short prompt in
  `prompts/mark_*`: does each piece make sense on its own ("it" and "they" must name what they mean); are there more
  copies of the same fact; is an unanswerable question really unanswerable (every section scanned by JEV, the likely ones read by Sonnet); does a
  careful reader get the answer from the marked text alone. **Python then checks every quote character for character
  against the file**; a key that fails is rejected, never fixed by hand.
- **Why.** A different company than the question writer, so their blind spots differ.
- **Result.** 79% of the 97 questions of the last full build usable in a fresh independent review by an AI agent,
  with no hand fixes; 90% of those answerable from one file, 37% of the 19 whose pieces sit in several files. Cost
  with JEV: $11-20 per ~100 questions (OpenAI's part not tracked per run).
- **What didn't work.** The cheaper Claude Haiku, given JEV's top band, accepted weak sentences, so Sonnet does that
  too. Finding every copy of an answer: 27%, then 45% of known copies, against an 85% target. Questions that need several
  pages stay below the 70% bar and are not in the scored sets.

**gpt-6.1-sol, final check of several-page questions.** A last read of each comparison or chain question by a different
company than the checks (Sonnet).

**Pooling (Claude Sonnet 5.5).** After a run, every passage the compared setups handed over that lacks a needed piece is
shown to Sonnet; an accepted place is added wherever exactly the same text appears. This is the standard way (TREC) to
find answer places the first labeling missed.
