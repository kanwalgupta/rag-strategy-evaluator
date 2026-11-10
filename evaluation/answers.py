# The answer step (stage C; DECISIONS 2026-11-08): for every question and every search setup, the passages the setup hands
# over (the same 2,000-token budget the search scores use) go to one fixed writer model with one fixed prompt, and its answer
# is saved. The writer is held constant so that a difference between answers comes from the search setup alone; the answers
# are graded later (Kanwal's hand labels now, the judge in PR #5). The model writes language only: every number here is
# counted in plain Python.
#   python -m evaluation.answers                          FastAPI dev questions x every setup (paid, a few cents)
#   python -m evaluation.answers --limit 2                the first 2 questions only, to read the trace before a full run
# The full mode of `python -m evaluation.run --config <file> --mode full` uses the same functions with the config's documents,
# questions, generator model and prompt; the constants below are the defaults.
import argparse
import asyncio
import json
import os
import time
from datetime import datetime

from evaluation.chunker import chunk_corpus, load_tokenizer
from evaluation.grader import within_budget
from evaluation.run import BUDGET, CHUNKINGS, CORPORA, OVERLAP, ROOT, grade, load_questions
from evaluation.search import BM25Search, EmbeddingSearch, HybridSearch
from evaluation.tokens import GeneratorTokens
from evaluation.writer import trace
from evaluation.env import load_env

PROMPT = ROOT / "prompts" / "answer_v1.txt"           # versioned file; a changed prompt gets a new file, never an edit
MODEL = "gpt-4o-mini-2024-07-18"                      # the generator chosen 2026-10-21, pinned to one version
PRICE_IN, PRICE_OUT = 0.15, 0.60                      # dollars per million tokens, OpenAI list price for gpt-4o-mini
PRICES = {MODEL: (PRICE_IN, PRICE_OUT)}               # a generator with no price here can't be held to a budget
COST_PER_ANSWER = 0.2803 / 675                        # measured: 675 FastAPI answers cost $0.2803 at the 2,000-token budget (2026-11-07)
SEARCHES = ["BM25", "bge-small", "hybrid"]            # random is the base rate for finding, not a setup anyone would answer from
AT_ONCE = 8                                           # calls in flight
MAX_TOKENS = 700                                      # longest answer; a reply cut at this length is flagged, never hidden
ACCOUNT_ERRORS = ("AuthenticationError", "PermissionDeniedError")   # a bad key or no access: retrying can't help
ACCOUNT_WORDS = ("insufficient_quota", "billing", "credit balance", "spending cap", "spend cap")


def setups():
    """Every chunking x search method that is compared: 3 x 3 = 9."""
    return [(c, m) for c in CHUNKINGS for m in SEARCHES]


def numbered(passages):
    """The passages as the writer sees them: numbered, each with the document it comes from."""
    return "\n\n".join(f"[{i}] (document: {p['doc']})\n{p['text']}" for i, p in enumerate(passages, 1))


def messages(prompt, question, passages):
    return [{"role": "system", "content": prompt},
            {"role": "user", "content": f"Passages:\n\n{numbered(passages)}\n\nQuestion: {question}"}]


def cost(tokens_in, tokens_out, model=MODEL):
    price_in, price_out = PRICES.get(model, (PRICE_IN, PRICE_OUT))
    return tokens_in * price_in / 1e6 + tokens_out * price_out / 1e6


def is_account_error(e):
    """The provider refuses for the account (bad key, no access, no credit): every later call would fail the same way."""
    return type(e).__name__ in ACCOUNT_ERRORS or any(w in str(e).lower() for w in ACCOUNT_WORDS)


async def answer_one(client, prompt, q, setup, passages, found, gate, model=MODEL, prompt_name=PROMPT.name, stopped=None,
                     spent=None, budget=float("inf")):
    """One question, one setup: the writer's answer with its tokens, cost and time. A failed call is kept as a row with
    its error, so a missing answer is counted, never silently dropped. No new call starts once the provider refused the
    account (`stopped` holds its reason) or `spent` (a one-item list: dollars so far) reached `budget`; those rows are kept
    unanswered too, and a resumed full run asks them again."""
    chunking, method = setup
    stopped, spent = [] if stopped is None else stopped, [0.0] if spent is None else spent
    row = {"id": q["id"], "question": q["question"], "kind": q.get("kind", ""), "tags": q.get("tags") or [],
           "answerable": bool(q["gold"]), "chunking": chunking, "method": method, "found": found,
           "passages": [{k: p[k] for k in ("doc", "start", "end", "text")} for p in passages],
           "model": model, "prompt": prompt_name}
    async with gate:
        if stopped or spent[0] >= budget:
            why = f"the provider refused the account ({stopped[0][:200]})" if stopped else f"the ${budget:.2f} budget is spent"
            row.update(answer=None, error=f"not asked: {why}")
            return row
        t0 = time.perf_counter()
        try:
            r = await client.chat.completions.create(model=model, temperature=0, max_tokens=MAX_TOKENS,
                                                     messages=messages(prompt, q["question"], passages))
        except Exception as e:                                          # the client already retried twice
            row.update(answer=None, error=f"{type(e).__name__}: {e}")
            if is_account_error(e):
                stopped.append(row["error"])
                trace.record("answer call stopped", id=q["id"], setup=f"{chunking}/{method}", error=row["error"])
            else:
                trace.record("answer failed", id=q["id"], setup=f"{chunking}/{method}", error=row["error"])
            return row
    u = r.usage
    row.update(answer=r.choices[0].message.content, cut_off=r.choices[0].finish_reason == "length",
               tokens_in=u.prompt_tokens, tokens_out=u.completion_tokens,
               cost=cost(u.prompt_tokens, u.completion_tokens, model), ms=round((time.perf_counter() - t0) * 1000))
    spent[0] += row["cost"]
    trace.record("answer", id=q["id"], setup=f"{chunking}/{method}", model=model, prompt=prompt_name,
                 passages=[(p["doc"], p["start"], p["end"]) for p in passages], question=q["question"],
                 answer=row["answer"], finish=r.choices[0].finish_reason, tokens_in=u.prompt_tokens,
                 tokens_out=u.completion_tokens)
    return row


def prepare(questions, corpus, chosen, docs=None, budget=BUDGET, tokenizer=None):
    """For every setup, the passages each question's search hands over (its ranked list cut to the token budget, exactly as
    the search scores count it) and whether the answer text is among them (None for a question with no answer in the
    documents). Local and free. docs = a documents folder (a config's); default: the built-in corpus's."""
    folder = docs or CORPORA[corpus][0] / "docs"
    tok, gen = load_tokenizer(), (GeneratorTokens(tokenizer) if tokenizer else GeneratorTokens())
    work = []
    for chunking in dict.fromkeys(c for c, _ in chosen):
        method, size = CHUNKINGS[chunking]
        chunks, _ = chunk_corpus(folder, tok, size, OVERLAP, method=method)
        bm25, bge = BM25Search(chunks), EmbeddingSearch(chunks)
        search = {"BM25": bm25.search, "bge-small": bge.search, "hybrid": HybridSearch(bm25, bge).search}
        for m in [m for c, m in chosen if c == chunking]:
            for q in questions:
                ranked = search[m](q["question"])
                found = grade(q, ranked, gen, budget=budget)["budget"] if q["gold"] else None
                work.append((q, (chunking, m), within_budget(ranked, budget, gen.count, gen.keep_end), found))
    return work


async def write_all(client, prompt, work, model=MODEL, prompt_name=PROMPT.name, stopped=None, budget=float("inf")):
    gate, stopped, spent = asyncio.Semaphore(AT_ONCE), [] if stopped is None else stopped, [0.0]
    return await asyncio.gather(*(answer_one(client, prompt, q, s, p, f, gate, model, prompt_name, stopped, spent, budget)
                                  for q, s, p, f in work))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", choices=[c for c in CORPORA if c != "squad"], default="fastapi")
    ap.add_argument("--split", choices=["dev"], default="dev")          # holdout stays unseen until the final run
    ap.add_argument("--limit", type=int, default=0, help="first N questions only (0 = all)")
    args = ap.parse_args()
    load_env()
    from openai import AsyncOpenAI

    questions = load_questions(args.split, args.corpus)
    questions = questions[:args.limit] if args.limit else questions
    out = ROOT / "results" / "answers" / f"{datetime.now():%Y-%m-%d_%H%M%S}_{args.corpus}_{args.split}"
    out.mkdir(parents=True, exist_ok=False)                             # never overwrite an earlier run
    print("trace:", trace.start(out, "answers"))
    work = prepare(questions, args.corpus, setups())
    print(f"{len(questions)} questions x {len(setups())} setups = {len(work)} answers; writer {MODEL}, prompt {PROMPT.name}")
    rows = asyncio.run(write_all(AsyncOpenAI(), PROMPT.read_text(encoding="utf-8"), work))
    with open(out / "answers.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    ok = [r for r in rows if r.get("answer") is not None]
    spent = sum(r["cost"] for r in ok)
    settings = {"corpus": args.corpus, "split": args.split, "questions": len(questions), "setups": setups(),
                "model": MODEL, "temperature": 0, "max_tokens": MAX_TOKENS, "prompt": PROMPT.name, "budget_tokens": BUDGET,
                "answers": len(rows), "failed": len(rows) - len(ok), "cut_off": sum(1 for r in ok if r["cut_off"]),
                "tokens_in": sum(r["tokens_in"] for r in ok), "tokens_out": sum(r["tokens_out"] for r in ok),
                "cost_usd": round(spent, 4), "run_at": datetime.now().strftime("%Y-%m-%d %H:%M")}
    (out / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    trace.stop()
    print(f"{len(ok)} answered, {settings['failed']} failed, {settings['cut_off']} cut off; spent ${spent:.4f}. "
          f"Saved: {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
