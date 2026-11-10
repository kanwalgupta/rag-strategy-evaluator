# The answer step (DECISIONS 2026-11-08): fake replies only, no API call, no cost.
import asyncio
import json
from types import SimpleNamespace as NS

import pytest

from evaluation import answers as a
from evaluation.writer import trace

Q = {"id": "fa-1", "question": "What is the root path?", "kind": "fact", "tags": [], "gold": [{"doc": "x.md"}]}
PASSAGES = [{"doc": "x.md", "start": 0, "end": 5, "text": "alpha", "chunk": 1},
            {"doc": "y.md", "start": 9, "end": 13, "text": "beta", "chunk": 2}]


class FakeClient:
    def __init__(self, reply="It is a prefix [1].", finish="stop", fail=None):
        self.sent, self.reply, self.finish, self.fail = [], reply, finish, fail
        self.chat = NS(completions=NS(create=self.create))

    async def create(self, **kw):
        self.sent.append(kw)
        if self.fail:
            raise self.fail
        return NS(choices=[NS(message=NS(content=self.reply), finish_reason=self.finish)],
                  usage=NS(prompt_tokens=1000, completion_tokens=100))


def run(client, passages=PASSAGES, found=True):
    return asyncio.run(a.answer_one(client, "RULES", Q, ("structure", "hybrid"), passages, found, asyncio.Semaphore(1)))


def test_nine_setups_three_chunkings_by_three_searches_no_random():
    assert len(a.setups()) == 9 and not any(m == "random" for _, m in a.setups())


def test_the_writer_sees_every_handed_passage_numbered_with_its_document_and_the_question():
    client = FakeClient()
    run(client)
    sent = client.sent[0]
    assert sent["messages"][0] == {"role": "system", "content": "RULES"}
    user = sent["messages"][1]["content"]
    assert "[1] (document: x.md)\nalpha" in user and "[2] (document: y.md)\nbeta" in user
    assert user.endswith("Question: What is the root path?")
    assert sent["model"] == a.MODEL and sent["temperature"] == 0


def test_a_row_keeps_the_answer_the_passages_tokens_and_the_cost_counted_in_python():
    row = run(FakeClient())
    assert row["answer"] == "It is a prefix [1]." and row["cut_off"] is False
    assert [p["doc"] for p in row["passages"]] == ["x.md", "y.md"] and "chunk" not in row["passages"][0]
    assert (row["tokens_in"], row["tokens_out"]) == (1000, 100)
    assert row["cost"] == pytest.approx(1000 * 0.15 / 1e6 + 100 * 0.60 / 1e6)
    assert (row["chunking"], row["method"], row["found"], row["answerable"]) == ("structure", "hybrid", True, True)


def test_a_reply_cut_at_the_length_limit_is_flagged():
    assert run(FakeClient(finish="length"))["cut_off"] is True


def test_a_failed_call_is_kept_as_a_row_with_its_error():
    row = run(FakeClient(fail=RuntimeError("rate limit")))
    assert row["answer"] is None and "rate limit" in row["error"]


def test_every_call_is_traced(tmp_path):
    path = trace.start(tmp_path, "answers")
    try:
        run(FakeClient())
    finally:
        trace.stop()
    event = json.loads(path.read_text(encoding="utf-8").splitlines()[0])
    assert event["event"] == "answer" and event["passages"] == [["x.md", 0, 5], ["y.md", 9, 13]]
    assert event["answer"] == "It is a prefix [1]." and event["tokens_in"] == 1000


def test_write_all_answers_every_item_of_the_work():
    client = FakeClient()
    work = [(Q, s, PASSAGES, None) for s in a.setups()]
    rows = asyncio.run(a.write_all(client, "RULES", work))
    assert len(rows) == 9 and len(client.sent) == 9


def test_no_new_call_starts_once_the_budget_is_spent(monkeypatch):
    """Each fake answer costs $0.00021 (1,000 tokens in, 100 out); a $0.0003 budget allows a second call, not a third."""
    monkeypatch.setattr(a, "AT_ONCE", 1)
    client = FakeClient()
    work = [(Q, s, PASSAGES, None) for s in a.setups()]
    rows = asyncio.run(a.write_all(client, "RULES", work, budget=0.0003))
    assert len(client.sent) == 2 and sum(r["answer"] is not None for r in rows) == 2
    assert all(r["error"] == "not asked: the $0.00 budget is spent" for r in rows[2:])


def test_an_account_refusal_stops_every_later_call():
    class AuthenticationError(Exception):
        pass
    client = FakeClient(fail=AuthenticationError("Incorrect API key provided"))
    stopped = []
    rows = asyncio.run(a.write_all(client, "RULES", [(Q, s, PASSAGES, None) for s in a.setups()], stopped=stopped))
    assert len(client.sent) <= a.AT_ONCE and stopped and all(r["answer"] is None for r in rows)
    assert a.is_account_error(RuntimeError("Error code: 429 - insufficient_quota")) and not a.is_account_error(RuntimeError("busy"))


def test_the_prompt_file_holds_the_rules_and_names_no_corpus():
    text = a.PROMPT.read_text(encoding="utf-8")
    assert "only what the passages say" in text and "do not answer" in text
    assert not any(w in text for w in ("FastAPI", "SQuAD", "Python", "API"))


def test_prepare_hands_over_the_budget_cut_and_the_budget_found_flag(monkeypatch):
    """The writer gets exactly what the search score counts: the ranked list cut at the 2,000-token budget, and `found`
    is the budget score (not top 5); a question with no answer in the documents gets None."""
    cut = []
    fake = lambda chunks: NS(search=lambda q: [f"ranked for {q}"])
    monkeypatch.setattr(a, "load_tokenizer", lambda: None)
    monkeypatch.setattr(a, "GeneratorTokens", lambda *name: NS(count=len, keep_end=None))
    monkeypatch.setattr(a, "chunk_corpus", lambda *args, **kw: ([], None))
    monkeypatch.setattr(a, "BM25Search", fake)
    monkeypatch.setattr(a, "EmbeddingSearch", fake)
    monkeypatch.setattr(a, "HybridSearch", lambda b, e: fake(None))
    monkeypatch.setattr(a, "grade", lambda q, ranked, gen, budget: {"budget": "budget score", "top5": "top-5 score"})
    monkeypatch.setattr(a, "within_budget", lambda ranked, budget, count, keep_end: cut.append(budget) or [ranked[0]])
    unanswerable = {**Q, "id": "fa-2", "gold": []}
    work = a.prepare([Q, unanswerable], "fastapi", [("size-500", "BM25"), ("structure", "hybrid")])
    assert len(work) == 4 and set(cut) == {2000}
    assert [w[3] for w in work] == ["budget score", None, "budget score", None]
    assert work[0][2] == ["ranked for What is the root path?"]
