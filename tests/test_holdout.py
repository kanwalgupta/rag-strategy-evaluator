# The judge on the 20 hold-out answers (DECISIONS 2026-11-10): matching, counts, ranges and the freeze. No API call.
import json

import pytest

from evaluation import holdout as ho


def rows():
    return [{"item": i, "id": f"fa-{i:03}", "chunking": "structure", "method": "hybrid", "fresh_question": i <= 2}
            for i in range(1, 5)]


def verdict(i, faithful, correct, setup="structure + hybrid"):
    return {"item": 99, "id": f"fa-{i:03}", "setup": setup, "verdict": {"faithful": faithful, "correct": correct}}


def test_verdicts_are_matched_on_question_and_setup_not_on_item_number():
    vs = [verdict(1, "yes", "correct"), verdict(2, "no", "wrong", setup="size-200 + BM25"), verdict(3, "no", "partly")]
    judged = ho.judged_items(rows(), vs)
    assert judged == {1: {"faithful": "yes", "correct": "correct"}, 3: {"faithful": "no", "correct": "partly"}}


def test_counts_give_agreement_and_catch_and_pass_rates():
    labels = {1: ("yes", "correct"), 2: ("no", "wrong"), 3: ("no", "partly"), 4: ("yes", "correct")}
    judged = {1: {"faithful": "yes", "correct": "correct"}, 2: {"faithful": "yes", "correct": "correct"},
              3: {"faithful": "no", "correct": "wrong"}, 4: {"faithful": "yes", "correct": "partly"}}
    c = ho.counts(judged, labels, [1, 2, 3, 4])
    assert c["faithful_agree"] == 3 and c["correct_agree"] == 1
    assert c["unfaithful_caught"] == (1, 2) and c["faithful_passed"] == (2, 2)
    assert c["not_correct_caught"] == (1, 2) and c["correct_passed"] == (1, 2)       # item 3: "wrong" for "partly" catches;
                                                                                     # item 2: "correct" for "wrong" misses


def test_the_range_is_wide_for_twenty_answers():
    low, high = ho.wilson(17, 20)
    assert 0.63 < low < 0.65 and 0.94 < high < 0.96                                   # 85% could be 64% to 95%
    assert ho.wilson(0, 0) == (None, None)


def test_the_last_label_per_item_wins_and_missing_items_are_named(tmp_path):
    path = tmp_path / "labels.jsonl"
    path.write_text("\n".join(json.dumps(x) for x in [{"item": 1, "faithful": "no", "correct": "wrong"},
                                                         {"item": 1, "faithful": "yes", "correct": "partly"},
                                                         {"item": 3, "faithful": "yes", "correct": "correct"}]) + "\n")
    labels, missing = ho.final_labels(path, 3)
    assert labels[1] == ("yes", "partly") and missing == [2]


def test_the_comparison_refuses_until_the_labels_are_complete_and_committed(tmp_path, monkeypatch):
    sample, labels = tmp_path / "s.jsonl", tmp_path / "l.jsonl"
    sample.write_text("\n".join(json.dumps(r) for r in rows()) + "\n")
    monkeypatch.setitem(ho.HOLDOUT, "sample", sample)
    monkeypatch.setitem(ho.HOLDOUT, "labels", labels)
    monkeypatch.setitem(ho.HOLDOUT, "n", 4)
    with pytest.raises(SystemExit, match="No hold-out labels"):
        ho.main([])
    labels.write_text("\n".join(json.dumps({"item": i, "faithful": "yes", "correct": "correct"}) for i in (1, 2, 3)) + "\n")
    with pytest.raises(SystemExit, match="missing items \\[4\\]"):
        ho.main([])
    labels.write_text("\n".join(json.dumps({"item": i, "faithful": "yes", "correct": "correct"}) for i in (1, 2, 3, 4)) + "\n")
    monkeypatch.setattr(ho, "frozen", lambda path: "l.jsonl has changes not committed")
    with pytest.raises(SystemExit, match="not frozen"):
        ho.main([])


def test_the_report_splits_fresh_questions_from_trap_answers(tmp_path):
    labels = {1: ("yes", "correct"), 2: ("yes", "correct"), 3: ("no", "wrong"), 4: ("yes", "correct")}
    judged = {i: {"faithful": f, "correct": c} for i, (f, c) in labels.items()}
    text = ho.report_text(rows(), judged, labels, ho.ROOT / "results" / "x")
    assert "## All 4\n" in text and "Faithful agreement: 4 of 4 (100%" in text         # the count comes from the rows
    assert "## Fresh questions (never among the 60)\n\n- Faithful agreement: 2 of 4" not in text
    assert text.count("Faithful agreement: 2 of 2 (100%") == 2                        # the two halves, 2 answers each


def test_the_comparison_reads_a_folder_outside_the_repo_and_skips_a_half_written_last_line(tmp_path, monkeypatch, capsys):
    sample, labels, folder = tmp_path / "s.jsonl", tmp_path / "l.jsonl", tmp_path / "verdicts"
    sample.write_text("\n".join(json.dumps(r) for r in rows()) + "\n")
    labels.write_text("\n".join(json.dumps({"item": i, "faithful": "yes", "correct": "correct"}) for i in (1, 2, 3, 4)) + "\n")
    folder.mkdir()
    whole = [json.dumps(verdict(i, "yes", "correct")) for i in (1, 2, 3)]
    (folder / "verdicts.jsonl").write_text("\n".join(whole) + '\n{"item": 4, "id": "fa-0')       # an interrupted run
    monkeypatch.setitem(ho.HOLDOUT, "sample", sample)
    monkeypatch.setitem(ho.HOLDOUT, "labels", labels)
    monkeypatch.setitem(ho.HOLDOUT, "n", 4)
    monkeypatch.setattr(ho, "frozen", lambda path: None)
    monkeypatch.setattr(ho, "ROOT", tmp_path)
    monkeypatch.setattr(ho, "new_folder", lambda parent, name: tmp_path)
    ho.main(["--verdicts", str(folder)])
    out = capsys.readouterr().out
    assert "half-written" in out and "Not judged in that run (left out above): items 4." in out
    (folder / "verdicts.jsonl").write_text('{"broken\n' + "\n".join(whole) + "\n")             # a broken line mid-file stops
    with pytest.raises(SystemExit, match="line 1 is not valid JSON"):
        ho.main(["--verdicts", str(folder)])
