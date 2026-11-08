# The composer's worked examples (Kanwal, 2026-11-05): no API call, no cost.
import json
import random

from evaluation.writer import examples as e


def test_a_question_asking_two_things_is_not_an_example():
    assert e.one_ask("What kinds of paid leave can employees take?")
    assert not e.one_ask("How do I set a cookie, and then how do I read it?")
    assert not e.one_ask("How is it different from Django, what advantages does it offer? Why?")
    assert not e.one_ask("How do I submit a claim and who approves it?")
    assert not e.one_ask("Did Britain have allies in that war, and did it turn to Japan later?")
    assert not e.one_ask("Which of the two won a Nobel Prize, and in what field?")
    assert e.one_ask("Do both annual leave and sick leave need a manager's approval?")         # 'both A and B' is one ask
    assert e.one_ask("Did Britain in the Seven Years' War and in the Rhineland crisis both avoid war?")


def test_own_examples_are_dev_questions_with_two_to_four_pieces_in_different_files(tmp_path, monkeypatch):
    def row(i, q, pieces, split="dev", src="hand-written"):
        gold = [{"doc": d, "text": f"text {i}{k}", "piece": k} for k, d in enumerate(pieces, 1)]
        return {"id": i, "question": q, "split": split, "source": src, "gold": gold}
    rows = [row("a", "What kinds of leave are there?", ["x", "y"]),
            row("b", "What kinds of pay are there?", ["x", "x"]),                       # one file
            row("c", "What kinds of rooms are there?", ["x", "y"], split="holdout"),     # holdout stays unseen
            row("d", "What kinds of desks are there?", ["p", "q", "r", "s", "t"]),       # too many pieces
            row("e", "How do I book, and how do I cancel?", ["x", "y"]),                 # two asks
            row("f", "What kinds of food are there?", ["x", "y"], src="llm-written")]
    path = tmp_path / "q.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    monkeypatch.setattr(e, "QUESTIONS", path)
    got = e.corpus_spread()
    assert [x["question"] for x in got] == ["What kinds of leave are there?", "What kinds of food are there?"]
    assert got[0]["parts"] == ["text a1", "text a2"]


def test_each_call_draws_two_good_and_two_bad_with_passages_and_a_better_version():
    shown = e.pick("spread", random.Random(3))
    assert shown.count("GOOD example") == 2 and shown.count("BAD example") == 2
    assert shown.count("Better:") == 2 and "Part 1 (page 1)" in shown
    draws = {e.pick("chain", random.Random(s)) for s in range(20)}
    assert len(draws) > 3                                                           # rotated, not one fixed block


def test_examples_name_no_code():
    text = json.dumps([e.GOOD_SPREAD, e.GOOD_CHAIN, e.BAD_SPREAD, e.BAD_CHAIN])
    assert not any(w in text for w in ("`", "def ", "()", "API", "FastAPI", "import"))
