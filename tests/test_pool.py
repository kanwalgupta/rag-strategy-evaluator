# Pooled judgments with fake judge replies: no model is called, nothing is paid.
import json

import pytest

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
    assert pool.new_places(ROW, [inside_key, shorter, new, dict(new)]) == [{**new, "origin": pool.JUDGED}]


def test_a_judged_place_overlapping_the_key_without_being_inside_it_is_not_added():
    wider = {"doc": "a.txt", "start": A, "end": A + 40, "text": TEXT[A:A + 40], "piece": 1}       # holds the key's span
    assert pool.new_places(ROW, [wider]) == []


def test_the_pooled_row_carries_the_new_place_as_a_copy_of_its_piece():
    new = {"doc": "a.txt", "start": B, "end": B + 29, "text": TEXT[B:B + 29], "piece": 1, "setups": ["size-200/BM25"]}
    out = pool.pooled_row(ROW, [new])
    assert out["gold"][-1] == {"doc": "a.txt", "start": B, "end": B + 29, "text": TEXT[B:B + 29], "piece": 1}
    assert out["gold"][:2] == ROW["gold"] and f"a.txt {B} piece 1 (pooled: judged)" in out["note"]
    assert pool.pooled_row(ROW, []) == ROW


# --- identical text is one copy everywhere (DECISIONS 2026-11-09, "Pooling wired into the pipeline") ---------------------
LINE = "credentials: Annotated[HTTPBasicCredentials, Depends(security)]"
DOCS = {"one.md": f"# Basic auth\n\nDeclare it:\n\n{LINE}\n\nThe object holds a username and a password.\n",
        "two.md": f"# Again\n\n{LINE}\n\nAnd once more, in the same file:\n\n{LINE}\n\nA near copy: {LINE.replace('security', 'secure')}\n",
        "three.md": "# Other\n\ncredentials: Annotated[HTTPBasicCredentials, Depends(security)] is used here too.\n",
        "four.md": "# Nothing\n\ncredentials: annotated[HTTPBasicCredentials, Depends(security)]\n"}    # case differs


def at(doc, n=0):
    """The start of the n-th exact occurrence of LINE in a document."""
    return pool.occurrences(LINE, DOCS[doc])[n]


def key_row():
    holds = "The object holds a username and a password"
    s = DOCS["one.md"].index(holds)
    first = {"doc": "one.md", "start": s, "end": s + len(holds), "text": holds, "piece": 1}
    other = {"doc": "one.md", "start": 2, "end": 12, "text": "Basic auth", "piece": 2}
    return {"id": "qw-001", "question": "What does the object hold?", "type": "lookup", "source": "llm-written",
            "split": "dev", "gold_mode": "all", "gold": [first, other], "reference_answer": holds,
            "expected_answer": "A username and a password.", "note": "n"}


def test_every_exact_occurrence_in_every_file_is_added_once_with_its_origin():
    row = key_row()
    judged = pool.new_places(row, [{"doc": "two.md", "start": at("two.md"), "end": at("two.md") + len(LINE), "text": LINE,
                                    "piece": 1, "setups": ["size-200/BM25"]}])
    twins = pool.same_text(row, judged, DOCS)
    places = sorted((t["doc"], t["start"]) for t in twins)
    assert places == [("one.md", at("one.md")), ("three.md", at("three.md")), ("two.md", at("two.md", 1))]
    assert all(DOCS[t["doc"]][t["start"]:t["end"]] == LINE == t["text"] for t in twins)        # positions slice exactly
    assert {t["piece"] for t in twins} == {1}
    assert {t["origin"] for t in twins} == {f"pooled: same text as two.md@{at('two.md')}"}
    assert not any(t["doc"] == "four.md" for t in twins)                                       # a near-match is never added
    assert len(set(places)) == len(places)                                                     # none twice


def test_an_occurrence_already_in_the_key_or_overlapping_it_is_not_added_again():
    row = key_row()
    row["gold"].append({"doc": "one.md", "start": at("one.md"), "end": at("one.md") + len(LINE), "text": LINE, "piece": 1})
    s3 = at("three.md")
    row["gold"].append({"doc": "three.md", "start": s3 + 13, "end": s3 + 21, "text": DOCS["three.md"][s3 + 13:s3 + 21],
                        "piece": 1})                                                           # overlaps the occurrence
    judged = pool.new_places(row, [{"doc": "two.md", "start": at("two.md"), "end": at("two.md") + len(LINE), "text": LINE,
                                    "piece": 1}])
    assert sorted((t["doc"], t["start"]) for t in pool.same_text(row, judged, DOCS)) == [("two.md", at("two.md", 1))]


def test_two_judged_copies_of_the_same_text_add_each_place_once():
    row = key_row()
    places = [{"doc": d, "start": at(d, n), "end": at(d, n) + len(LINE), "text": LINE, "piece": 1}
              for d, n in (("two.md", 0), ("two.md", 1))]
    judged = pool.new_places(row, places)
    twins = pool.same_text(row, judged, DOCS)
    every = [(p["doc"], p["start"]) for p in judged + twins]
    assert sorted(every) == sorted([("one.md", at("one.md")), ("three.md", at("three.md")), ("two.md", at("two.md")),
                                    ("two.md", at("two.md", 1))])


def test_judge_all_adds_the_same_text_found_in_a_passage_the_judge_rejected(tmp_path, monkeypatch):
    (tmp_path / "docs").mkdir()
    for name, text in DOCS.items():
        (tmp_path / "docs" / name).write_text(text, encoding="utf-8", newline="")
    monkeypatch.setattr(pool, "folder_of", lambda corpus: tmp_path)
    row = key_row()
    p1 = {"doc": "two.md", "start": 0, "end": len(DOCS["two.md"]), "text": DOCS["two.md"]}
    p2 = {"doc": "three.md", "start": 0, "end": len(DOCS["three.md"]), "text": DOCS["three.md"]}

    def ask(system, user, schema):                    # accepts the line in two.md; says three.md states nothing
        if schema is Verdict:
            return Verdict(yes=True, quote="")
        return Copies(stated=[Stated(piece=1, quote=LINE)] if "# Again" in user else [])
    todo = {"qw-001": {"id": "qw-001", "passages": 2, "todo": [{"passage": p1, "setups": ["s/BM25"], "pieces": [1]},
                                                              {"passage": p2, "setups": ["s/hybrid"], "pieces": [1]}]}}
    added = pool.judge_all([row], todo, "fastapi", ask)["qw-001"]["added"]
    assert [(a["doc"], a["start"], a["origin"].split(" as ")[0]) for a in added] == [
        ("one.md", at("one.md"), "pooled: same text"), ("three.md", at("three.md"), "pooled: same text"),
        ("two.md", at("two.md"), "pooled: judged"), ("two.md", at("two.md", 1), "pooled: same text")]
    out = pool.pooled_row(row, added)
    assert f"three.md {at('three.md')} piece 1 (pooled: same text as two.md@{at('two.md')})" in out["note"]
    from evaluation.check_questions import check_rows
    assert check_rows([json.dumps(out)], DOCS, "pooled.jsonl") == ([out], [])                  # the checker's rules hold


def test_a_one_place_row_that_gains_a_copy_becomes_an_any_row_the_checker_accepts():
    from evaluation.check_questions import check_rows
    s = DOCS["one.md"].index("username")
    row = {"id": "q1", "question": "What does it hold?", "type": "lookup", "source": "llm-written", "split": "dev",
           "gold": [{"doc": "one.md", "start": s, "end": s + 8}], "reference_answer": "username", "expected_answer": "A username."}
    copy = {"doc": "one.md", "start": at("one.md"), "end": at("one.md") + len(LINE), "text": LINE, "piece": 1,
            "origin": pool.JUDGED}
    out = pool.pooled_row(row, [copy])
    assert out["gold_mode"] == "any" and out["gold"][0]["text"] == "username" and "piece" not in out["gold"][1]
    assert check_rows([json.dumps(out)], DOCS, "p.jsonl")[1] == []


def test_the_one_command_runs_collect_then_judge_and_writes_the_same_files(tmp_path, monkeypatch):
    (tmp_path / "docs").mkdir()
    (tmp_path / "generated").mkdir()
    (tmp_path / "docs" / "a.txt").write_text(TEXT, encoding="utf-8", newline="")
    unanswerable = {"id": "qw-002", "question": "Is it snowy?", "type": "unanswerable", "gold": [], "note": ""}
    (tmp_path / "generated" / "q.jsonl").write_text(json.dumps(ROW) + "\n" + json.dumps(unanswerable) + "\n", encoding="utf-8")
    monkeypatch.setattr(pool, "folder_of", lambda corpus: tmp_path)
    steps = []

    def collect(rows, corpus):
        steps.append("collect")
        return [{"id": "qw-001", "passages": 1, "todo": [{"passage": LATER, "setups": ["size-200/BM25"], "pieces": [1, 2]}]}]

    def anthropic_ask():
        steps.append("judge")
        return fake((1, "Fresno's climate is semi-arid")), lambda: 0.0, {"in": 0, "out": 0}
    monkeypatch.setattr(pool, "collect", collect)
    monkeypatch.setattr(pool, "anthropic_ask", anthropic_ask)
    try:
        pool.main(["all", "--corpus", "squad", "--questions", "generated/q.jsonl", "--budget", "1"])
    finally:
        pool.trace.stop()
    assert steps == ["collect", "judge"]
    gen = tmp_path / "generated"
    assert (gen / "q_pool_todo.jsonl").exists() and "qw-001" in json.loads((gen / "q_pool_report.json").read_text("utf-8"))
    pooled = [json.loads(line) for line in open(gen / "q_pooled.jsonl", encoding="utf-8")]
    assert [r["id"] for r in pooled] == ["qw-001", "qw-002"]                    # the unanswerable row kept unchanged
    assert pooled[0]["gold"][-1]["start"] == B and pooled[1] == unanswerable


def test_an_answerable_question_not_judged_is_left_out_of_the_pooled_key(tmp_path):
    path = tmp_path / "q.jsonl"
    other = {**ROW, "id": "qw-003"}
    path.write_text(json.dumps(ROW) + "\n" + json.dumps(other) + "\n", encoding="utf-8")
    out = pool.write_pooled(path, {"qw-001": {"added": []}})
    assert out == tmp_path / "q_pooled.jsonl"
    assert [json.loads(line)["id"] for line in open(out, encoding="utf-8")] == ["qw-001"]


def test_judge_and_all_need_a_budget(capsys):
    for step in ("judge", "all"):
        with pytest.raises(SystemExit):
            pool.main([step, "--corpus", "squad", "--questions", "x.jsonl"])
        assert "needs --budget" in capsys.readouterr().err


def test_judge_all_reads_the_files_and_stops_at_the_budget(tmp_path, monkeypatch):
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "a.txt").write_text(TEXT, encoding="utf-8", newline="")
    monkeypatch.setattr(pool, "folder_of", lambda corpus: tmp_path)
    todo = {"qw-001": {"id": "qw-001", "passages": 3, "todo": [{"passage": LATER, "setups": ["size-200/BM25"], "pieces": [1, 2]}]}}
    report = pool.judge_all([ROW], todo, "squad", fake((1, "Fresno's climate is semi-arid")))
    assert report["qw-001"]["judged"] == 1 and report["qw-001"]["added"][0]["start"] == B
    assert report["qw-001"]["added"][0]["setups"] == ["size-200/BM25"]
    assert pool.judge_all([ROW], todo, "squad", fake(), budget=1, spent=lambda: 2.0) == {}
