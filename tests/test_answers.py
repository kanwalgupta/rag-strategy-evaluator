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


def test_the_prompt_file_holds_the_rules_and_names_no_corpus():
    text = a.PROMPT.read_text(encoding="utf-8")
    assert "only what the passages say" in text and "do not answer" in text
    assert not any(w in text for w in ("FastAPI", "SQuAD", "Python", "API"))
