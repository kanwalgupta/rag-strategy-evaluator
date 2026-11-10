# Kanwal's answer labels (DECISIONS 2026-11-08): the sample rule, the blind page and the saved labels. No API call.
import collections
import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer as HTTPServer

import pytest

from evaluation import label as lb

SETUPS = [(c, m) for c in ("size-500", "size-200", "structure") for m in ("BM25", "bge-small", "hybrid")]


def question(i, gold=True, tags=()):
    return {"id": f"fa-{i:03}", "question": f"q{i}", "gold": [{"doc": "x.md", "text": "t"}] if gold else [],
            "tags": list(tags), "expected_answer": f"e{i}", "note": ""}


QUESTIONS = ([question(i, gold=False) for i in range(10)] + [question(i, tags=["partly-answerable"]) for i in range(10, 20)]
             + [question(i, tags=["paraphrase"]) for i in range(20, 75)])
ANSWERS = [{"id": q["id"], "question": q["question"], "chunking": c, "method": m, "found": True, "answer": f"a {q['id']} {c} {m}",
            "passages": [], "tokens_in": 1, "tokens_out": 1, "cost": 0.0, "ms": 1} for q in QUESTIONS for c, m in SETUPS]


def test_the_sample_holds_every_trap_question_and_sixty_distinct_questions():
    rows = lb.sample(ANSWERS, QUESTIONS)
    assert len(rows) == 60 and len({r["id"] for r in rows}) == 60
    assert sum(r["trap"] for r in rows) == 20                                   # all 10 unanswerable + all 10 partly answered
    assert [r["item"] for r in rows] == list(range(1, 61))


def test_the_setups_are_dealt_out_evenly():
    counts = collections.Counter((r["chunking"], r["method"]) for r in lb.sample(ANSWERS, QUESTIONS))
    assert len(counts) == 9 and max(counts.values()) - min(counts.values()) <= 1


def test_the_same_inputs_always_give_the_same_sample():
    assert lb.sample(ANSWERS, QUESTIONS) == lb.sample(ANSWERS, QUESTIONS)


def test_each_sampled_answer_carries_its_own_key():
    r = lb.sample(ANSWERS, QUESTIONS)[0]
    q = next(q for q in QUESTIONS if q["id"] == r["id"])
    assert r["expected_answer"] == q["expected_answer"] and r["answer"] == f"a {r['id']} {r['chunking']} {r['method']}"


def test_the_holdout_has_no_labeled_answer_half_fresh_questions_and_half_traps():
    labeled = lb.sample(ANSWERS, QUESTIONS)
    rows = lb.holdout_sample(ANSWERS, QUESTIONS, labeled)
    assert len(rows) == 20 and len({r["id"] for r in rows}) == 20 and [r["item"] for r in rows] == list(range(1, 21))
    used = {r["id"]: (r["chunking"], r["method"]) for r in labeled}
    fresh = [r for r in rows if r["fresh_question"]]
    assert len(fresh) == 10 and not {r["id"] for r in fresh} & set(used)            # questions the 60 never used
    again = [r for r in rows if not r["fresh_question"]]
    assert len(again) == 10 and all(r["trap"] for r in again)
    assert all((r["chunking"], r["method"]) != used[r["id"]] for r in again)          # another setup's answer
    assert lb.holdout_sample(ANSWERS, QUESTIONS, labeled) == rows                      # repeatable


def test_the_holdout_skips_an_answer_whose_text_was_already_labeled():
    labeled = lb.sample(ANSWERS, QUESTIONS)
    same = {r["id"]: r["answer"] for r in labeled}
    copies = [{**a, "answer": " " + same.get(a["id"], a["answer"])} for a in ANSWERS]  # every setup wrote the labeled text
    with pytest.raises(SystemExit):                                                    # (spacing aside): no new trap answer
        lb.holdout_sample(copies, QUESTIONS, labeled)
    tid = next(r["id"] for r in labeled if r["trap"])
    used = next((r["chunking"], r["method"]) for r in labeled if r["id"] == tid)
    other = next(s for s in SETUPS if s != used)
    one_new = [{**a, "answer": "new text"} if (a["id"], a["chunking"], a["method"]) == (tid, *other) else a for a in copies]
    trap_row, = [r for r in lb.holdout_sample(one_new, QUESTIONS, labeled, n=2) if not r["fresh_question"]]
    assert trap_row["id"] == tid and trap_row["answer"] == "new text"            # the only trap answer not yet seen


def test_the_page_never_shows_the_setup_or_the_search_score():
    shown = lb.blind(lb.sample(ANSWERS, QUESTIONS)[0])
    assert not {"chunking", "method", "found", "trap"} & set(shown) and "answer" in shown


@pytest.mark.parametrize("label,ok", [({"item": 1, "faithful": "yes", "correct": "partly"}, True),
                                      ({"item": 1, "faithful": "maybe", "correct": "partly"}, False),
                                      ({"item": 1, "faithful": "no"}, False),
                                      ({"item": "1", "faithful": "no", "correct": "wrong"}, False)])
def test_only_a_complete_label_on_the_rubric_is_accepted(label, ok):
    assert lb.valid(label) is ok


def test_the_page_saves_each_click_and_the_latest_label_wins(tmp_path, monkeypatch):
    monkeypatch.setattr(lb, "SAMPLE", tmp_path / "sample.jsonl")
    monkeypatch.setattr(lb, "LABELS", tmp_path / "labels.jsonl")
    lb.SAMPLE.write_text("".join(json.dumps(r) + "\n" for r in lb.sample(ANSWERS, QUESTIONS)), encoding="utf-8")
    server = HTTPServer(("127.0.0.1", 0), lb.Page)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}"

    def post(body):
        req = urllib.request.Request(url + "/label", json.dumps(body).encode(), {"Content-Type": "application/json"})
        return urllib.request.urlopen(req).status

    try:
        assert post({"item": 3, "faithful": "yes", "correct": "wrong"}) == 200
        assert post({"item": 3, "faithful": "yes", "correct": "correct", "note": "changed my mind"}) == 200
        with pytest.raises(urllib.error.HTTPError):
            post({"item": 4, "faithful": "perhaps", "correct": "correct"})
        data = json.load(urllib.request.urlopen(url + "/items"))
    finally:
        server.shutdown()
    assert len(data["items"]) == 60 and "chunking" not in data["items"][0]
    assert data["labels"]["3"]["correct"] == "correct" and "4" not in data["labels"]
    assert len(lb.LABELS.read_text(encoding="utf-8").splitlines()) == 2        # every click kept, the latest wins


def test_the_order_is_shuffled_so_position_does_not_reveal_the_trap_questions():
    traps = [r["trap"] for r in lb.sample(ANSWERS, QUESTIONS)]
    assert traps != sorted(traps, reverse=True)                                 # unshuffled, all 20 traps come first


@pytest.mark.parametrize("item", [0, 61, True])
def test_a_label_for_an_item_outside_the_sample_is_refused(item):
    assert not lb.valid({"item": item, "faithful": "yes", "correct": "correct"})
