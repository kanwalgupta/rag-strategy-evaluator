# Pooled judgments with fake judge replies: no model is called, nothing is paid.
from evaluation import pool
from evaluation.pool import Copies, Stated, Verdict

TEXT = ("Fresno has a semi-arid climate. Summers are hot and dry.\n\n"
        "Later on: Fresno's climate is semi-arid, with hot summers.\n\n"
        "Jacksonville is humid subtropical.")
A = TEXT.index("Fresno has")
B = TEXT.index("Fresno's climate")
C = TEXT.index("Jacksonville is")


def span(start, end, piece=None, doc="a.txt"):
    g = {"doc": doc, "start": start, "end": end, "text": TEXT[start:end]}
    return g | ({"piece": piece} if piece else {})


ROW = {"id": "qw-001", "question": "Are Fresno and Jacksonville both semi-arid?", "expected_answer": "No.", "gold_mode": "all",
       "gold": [span(A, A + 30, 1), span(C, C + 33, 2)], "note": "n"}
LATER = {"doc": "a.txt", "start": B, "end": C - 2, "text": TEXT[B:C - 2]}


def fake(*stated, alone=True):
    """The judge's replies: the stated parts for a passage, and `alone` for every 'does it make sense alone?' question."""
    def ask(system, user, schema):
        if schema is Verdict:
            return Verdict(yes=alone, quote="Fresno" if alone else "")
        return Copies(stated=[Stated(piece=p, quote=q) for p, q in stated])
    return ask


def test_pool_keeps_each_passage_once_with_every_setup_that_returned_it():
    p = {"doc": "a.txt", "start": 0, "end": 10, "text": TEXT[:10]}
    work = [(ROW, ("size-500", "BM25"), [p], True), (ROW, ("size-200", "hybrid"), [dict(p)], True)]
    assert pool.pool(work) == {"qw-001": [(p, ["size-500/BM25", "size-200/hybrid"])]}


def test_a_passage_that_already_holds_a_piece_is_not_asked_about_it():
    holds_piece_1 = {"doc": "a.txt", "start": 0, "end": B, "text": TEXT[:B]}
    assert pool.open_pieces(ROW, holds_piece_1) == [2]
    assert pool.open_pieces(ROW, LATER) == [1, 2]


def test_a_quote_found_exactly_becomes_a_place_with_its_piece():
    found, thrown = pool.judge_passage(fake((1, "Fresno's climate is semi-arid")), ROW, LATER, [1, 2], TEXT, "a general reader")
    assert found == [{"doc": "a.txt", "start": B, "end": B + 29, "text": "Fresno's climate is semi-arid", "piece": 1}]
    assert thrown == []


def test_a_quote_not_in_the_passage_or_for_a_piece_not_asked_is_thrown_away():
    reply = fake((1, "Fresno is semi-arid"), (2, "Fresno's climate is semi-arid"), (1, "Jacksonville is humid"))
    found, thrown = pool.judge_passage(reply, ROW, LATER, [1], TEXT, "a general reader")
    assert found == []
    assert thrown == ["Fresno is semi-arid", "Fresno's climate is semi-arid", "Jacksonville is humid"]


def test_a_quote_that_does_not_make_sense_alone_is_thrown_away():
    reply = fake((1, "Fresno's climate is semi-arid"), alone=False)
    assert pool.judge_passage(reply, ROW, LATER, [1, 2], TEXT, "x") == ([], ["Fresno's climate is semi-arid"])


def test_no_reply_adds_nothing():
    assert pool.judge_passage(lambda s, u, schema: None, ROW, LATER, [1], TEXT, "x") == ([], [])


def test_a_place_inside_the_key_or_found_twice_is_added_once_or_not_at_all():
    inside_key = {"doc": "a.txt", "start": A, "end": A + 10, "text": TEXT[A:A + 10], "piece": 1}
    new = {"doc": "a.txt", "start": B, "end": B + 29, "text": TEXT[B:B + 29], "piece": 1}
    shorter = {"doc": "a.txt", "start": B, "end": B + 16, "text": TEXT[B:B + 16], "piece": 1}
    assert pool.new_places(ROW, [inside_key, shorter, new, dict(new)]) == [new]


def test_the_pooled_row_carries_the_new_place_as_a_copy_of_its_piece():
    new = {"doc": "a.txt", "start": B, "end": B + 29, "text": TEXT[B:B + 29], "piece": 1, "setups": ["size-200/BM25"]}
    out = pool.pooled_row(ROW, [new])
    assert out["gold"][-1] == {"doc": "a.txt", "start": B, "end": B + 29, "text": TEXT[B:B + 29], "piece": 1}
    assert out["gold"][:2] == ROW["gold"] and f"a.txt {B} piece 1" in out["note"]
    assert pool.pooled_row(ROW, []) == ROW


def test_judge_all_reads_the_files_and_stops_at_the_budget(tmp_path, monkeypatch):
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "a.txt").write_text(TEXT, encoding="utf-8", newline="")
    monkeypatch.setattr(pool, "folder_of", lambda corpus: tmp_path)
    todo = {"qw-001": {"id": "qw-001", "passages": 3, "todo": [{"passage": LATER, "setups": ["size-200/BM25"], "pieces": [1, 2]}]}}
    report = pool.judge_all([ROW], todo, "squad", fake((1, "Fresno's climate is semi-arid")))
    assert report["qw-001"]["judged"] == 1 and report["qw-001"]["added"][0]["start"] == B
    assert report["qw-001"]["added"][0]["setups"] == ["size-200/BM25"]
    assert pool.judge_all([ROW], todo, "squad", fake(), budget=1, spent=lambda: 2.0) == {}
