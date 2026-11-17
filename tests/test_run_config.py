# Tests for running on your own documents through a config file (python -m evaluation.run --config): a tiny documents
# folder and questions file are built in a temporary folder, with every answer position found by Python in the text.
import csv
import json

import pytest

import evaluation.run as run
from evaluation import config as cfg

DOCS = {
    "garden.md": "# Watering\n\nTomato plants need deep watering twice a week in summer. Water at the base of the plant in "
                 "the early morning so the leaves stay dry.\n\n# Soil\n\nRaised beds drain faster than ground beds. Mix one "
                 "part compost with two parts topsoil before planting.\n\n## Mulch\n\nA layer of straw mulch keeps the soil "
                 "moist and stops weeds from growing.\n",
    "kitchen.txt": "Bread dough rises best in a warm room. Leave it covered for ninety minutes until it doubles in size.\n\n"
                   "Store flour in a sealed jar in a cool cupboard so it stays fresh for six months.\n\nA cast iron pan must "
                   "be dried on the stove after washing, or it will rust.\n",
    "tools.md": "# Sharpening\n\nSharpen a pruning saw with a small triangular file, one stroke per tooth.\n\n# Storage\n\n"
                "Hang shovels on the wall of the shed so the blades stay off the damp floor.\n",
}
QUESTIONS = [   # (question, file, answer text as it stands in the file)
    ("How often should tomatoes be watered in summer?", "garden.md", "twice a week in summer"),
    ("What do I mix compost with before planting?", "garden.md", "Mix one part compost with two parts topsoil before planting"),
    ("How long does bread dough need to rise?", "kitchen.txt", "Leave it covered for ninety minutes until it doubles in size"),
    ("How do I stop a cast iron pan from rusting?", "kitchen.txt", "A cast iron pan must be dried on the stove after washing"),
    ("Which file sharpens a pruning saw?", "tools.md", "a small triangular file"),
    ("Where should shovels be kept?", "tools.md", "Hang shovels on the wall of the shed"),
    ("What does straw mulch do?", "garden.md", "keeps the soil moist and stops weeds from growing"),
]


def row(i, question, doc, answer, source="hand-written", split="dev"):
    start = DOCS[doc].index(answer)
    return {"id": f"q{i}", "question": question, "type": "lookup", "source": source, "split": split,
            "gold": [{"doc": doc, "start": start, "end": start + len(answer)}], "reference_answer": answer,
            "expected_answer": answer}


UNANSWERABLE = {"id": "q99", "question": "What is the best fertilizer for roses?", "type": "unanswerable",
                "source": "hand-written", "split": "dev", "gold": [], "reference_answer": "NOT IN CORPUS",
                "expected_answer": "The documents don't say."}


def make(tmp_path, rows=None, config=None):
    """A documents folder, a questions file and a config in tmp_path; returns the config's path."""
    (tmp_path / "docs").mkdir(exist_ok=True)
    for name, text in DOCS.items():
        (tmp_path / "docs" / name).write_text(text, encoding="utf-8", newline="")
    rows = [row(i, *q) for i, q in enumerate(QUESTIONS, 1)] + [UNANSWERABLE] if rows is None else rows
    (tmp_path / "questions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    path = tmp_path / "my.toml"
    path.write_text(config if config is not None else
                    '[corpus]\nname = "tiny"\ndocuments = "docs"\nquestions = "questions.jsonl"\n'
                    '[report]\nresults_folder = "out"\n', encoding="utf-8")
    return path


def csv_rows(path):
    return list(csv.DictReader(open(path, encoding="utf-8")))


def test_end_to_end_a_config_run_writes_the_report_and_a_winning_config_that_runs_again(tmp_path, capsys):
    out = run.main(["--config", str(make(tmp_path))])
    assert out.parent == (tmp_path / "out").resolve() and out.name.endswith("_tiny_dev")
    report = (out / "REPORT.md").read_text(encoding="utf-8")
    assert "## tiny: dataset questions (7 answerable, 1 unanswerable not scored" in report
    assert "**Recommended:" in report and "## Winning configuration" in report
    recs = csv_rows(out / "recommendation.csv")
    assert len(recs) == 12                                                 # 3 chunkings x 4 searches; random never a candidate
    best, = [r for r in recs if r["recommended"] == "True"]

    win_path = out / "winning_config.toml"
    win, used = cfg.load(win_path), cfg.load(tmp_path / "my.toml")
    assert win["search"]["chunkings"] == [best["chunking"]] and win["search"]["methods"] == [best["method"]]
    assert {s: v for s, v in win.items() if s != "search"} == {s: v for s, v in used.items() if s != "search"}
    text = win_path.read_text(encoding="utf-8")
    assert f"for {float(best['budget']):.0%} of these questions" in text
    assert 'Picked on: the "tiny" questions, 7 answerable dev questions.' in text
    assert "Margin of error:" in text and f"Results folder: {out.as_posix()}" in text

    again = run.main(["--config", str(win_path)])                        # the winning config, fed back in
    assert again != out and again.parent == out.parent
    first = {(r["id"], r["budget"], r["rr"]) for r in csv_rows(out / "per_question.csv")
             if (r["chunking"], r["method"]) == (best["chunking"], best["method"])}
    second = {(r["id"], r["budget"], r["rr"]) for r in csv_rows(again / "per_question.csv")}
    assert first == second                                                 # the same setup scores the same, question by question
    assert (again / "winning_config.toml").exists()
    settings = json.loads((again / "settings.json").read_text(encoding="utf-8"))
    assert settings["config"] == str(win_path.resolve()) and settings["methods"] == [best["method"]]


def test_the_config_names_the_reranker_and_how_many_candidates_it_reorders(tmp_path, monkeypatch):
    from conftest import WordOverlapReranker
    asked = []
    monkeypatch.setattr(run, "load_reranker", lambda *a: asked.append(a) or WordOverlapReranker())
    config = ('[corpus]\nname = "tiny"\ndocuments = "docs"\nquestions = "questions.jsonl"\n[report]\nresults_folder = "out"\n'
              '[search]\nmethods = ["hybrid", "rerank"]\nrerank_model = "BAAI/bge-reranker-v2-m3"\n'
              'rerank_revision = "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"\nrerank_candidates = 3\n')
    out = run.main(["--config", str(make(tmp_path, config=config))])
    assert asked == [("BAAI/bge-reranker-v2-m3", "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e")]   # loaded once per run
    assert {r["method"] for r in csv_rows(out / "per_question.csv")} == {"hybrid", "rerank"}
    settings = json.loads((out / "settings.json").read_text(encoding="utf-8"))
    assert settings["rerank"].startswith("hybrid's top 3 reordered by BAAI/bge-reranker-v2-m3 at revision 953dc6f")
    assert "at most 1024 tokens" in settings["rerank"]
    speed = [r for r in csv_rows(out / "speed.csv") if r["method"] == "rerank"]
    assert {r["rounds"] for r in speed} == {"1"} and {r["rounds"] for r in csv_rows(out / "speed.csv")} == {"1", "5"}


def test_a_run_without_rerank_loads_no_reranker(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "load_reranker", lambda *a: pytest.fail("the re-ranker was loaded"))
    config = ('[corpus]\nname = "tiny"\ndocuments = "docs"\nquestions = "questions.jsonl"\n[report]\nresults_folder = "out"\n'
              '[search]\nmethods = ["BM25"]\n')
    out = run.main(["--config", str(make(tmp_path, config=config))])
    assert json.loads((out / "settings.json").read_text(encoding="utf-8"))["rerank"] == "not run"


def two_writers():
    """The 7 questions written twice, by two writers (sources), with their own ids: two groups of 7, 14 in all."""
    return [row(i, *q) for i, q in enumerate(QUESTIONS, 1)] + \
        [{**row(i, *q, source="llm-written"), "id": f"q{i}b"} for i, q in enumerate(QUESTIONS, 1)]


def test_the_winner_is_picked_on_all_questions_together_and_each_groups_pick_is_shown(tmp_path):
    out = run.main(["--config", str(make(tmp_path, two_writers()))])
    recs = csv_rows(out / "recommendation.csv")
    assert [g for g in dict.fromkeys(r["group"] for r in recs)] == [run.ALL, "tiny hand-written", "tiny llm-written"]
    every = [r for r in recs if r["group"] == run.ALL]
    assert len(every) == 12 and {r["n"] for r in every} == {"14"}
    # the all-questions score of a setup is its mean over all 14 questions, from per_question.csv: the same rule, more questions
    per_q = csv_rows(out / "per_question.csv")
    for r in every:
        mine = [float(x["budget"] == "True") for x in per_q if (x["chunking"], x["method"]) == (r["chunking"], r["method"])]
        assert len(mine) == 14 and float(r["budget"]) == pytest.approx(sum(mine) / 14)
    best, = [r for r in every if r["recommended"] == "True"]
    assert float(best["budget"]) == max(float(r["budget"]) for r in every)
    win = cfg.load(out / "winning_config.toml")
    assert (win["search"]["chunkings"], win["search"]["methods"]) == ([best["chunking"]], [best["method"]])
    text = (out / "winning_config.toml").read_text(encoding="utf-8")
    assert "Picked on: all 14 answerable dev questions together (every question group)." in text
    assert 'Question group "tiny hand-written" on its own (7 answerable) picked' in text
    assert 'Question group "tiny llm-written" on its own (7 answerable) picked' in text
    report = (out / "REPORT.md").read_text(encoding="utf-8")
    assert report.index("## tiny: all questions (14 answerable") < report.index("## tiny: hand-written questions (7 answerable")
    assert "picked on all 14 answerable dev questions together" in report and "Each other group's own pick" in report
    assert "- tiny llm-written (7 answerable):" in report


def test_pick_group_still_names_one_group_and_the_all_questions_pick_is_listed_beside_it(tmp_path):
    config = ('[corpus]\nname = "tiny"\ndocuments = "docs"\nquestions = "questions.jsonl"\n'
              '[report]\nresults_folder = "out"\npick_group = "tiny llm-written"\n')
    out = run.main(["--config", str(make(tmp_path, two_writers(), config))])
    text = (out / "winning_config.toml").read_text(encoding="utf-8")
    assert 'Picked on: the "tiny llm-written" questions, 7 answerable dev questions.' in text
    assert "All questions together (14 answerable) picked" in text


def test_all_questions_pick_a_winner_even_when_every_group_alone_is_too_small(tmp_path):
    rows = [row(i, *q, source="hand-written" if i <= 3 else "llm-written") for i, q in enumerate(QUESTIONS, 1)]
    out = run.main(["--config", str(make(tmp_path, rows))])
    assert {r["group"] for r in csv_rows(out / "recommendation.csv")} == {run.ALL}
    assert "Picked on: all 7 answerable dev questions together" in (out / "winning_config.toml").read_text(encoding="utf-8")


def test_a_config_without_questions_explains_how_to_get_them(tmp_path):
    path = make(tmp_path, config='[corpus]\ndocuments = "docs"\n')
    with pytest.raises(SystemExit) as stop:
        run.main(["--config", str(path)])
    msg = str(stop.value)
    assert "No questions file" in msg and "question writer" in msg and "paid step" in msg and "GRADING_RULES" in msg


def test_a_questions_file_with_a_wrong_span_is_refused_with_the_problem(tmp_path):
    bad = row(1, *QUESTIONS[0])
    bad["gold"][0]["end"] += 3                                             # the span no longer cuts the answer exactly
    with pytest.raises(SystemExit) as stop:
        run.main(["--config", str(make(tmp_path, [bad]))])
    msg = str(stop.value)
    assert "1 problem(s); nothing was scored" in msg and "q1" in msg and "expected 'twice a week in summer'" in msg


def test_a_questions_file_that_is_not_json_or_misses_fields_is_refused_without_a_traceback(tmp_path):
    path = make(tmp_path, [{"id": "q1", "question": "Where?"}])
    with open(tmp_path / "questions.jsonl", "a", encoding="utf-8") as f:
        f.write("not json\n")
    with pytest.raises(SystemExit) as stop:
        run.main(["--config", str(path)])
    assert "missing fields" in str(stop.value) and "not valid JSON" in str(stop.value)


def test_a_config_problem_stops_with_its_message(tmp_path):
    path = make(tmp_path, config='[corpus]\ndocuments = "docs"\nsplit = "train"\n')
    with pytest.raises(SystemExit) as stop:
        run.main(["--config", str(path)])
    assert str(stop.value).startswith("Config problem:") and "corpus.split" in str(stop.value)


def test_no_answerable_question_in_the_split_is_said_plainly(tmp_path):
    rows = [row(1, *QUESTIONS[0], split="holdout")]
    with pytest.raises(SystemExit) as stop:
        run.main(["--config", str(make(tmp_path, rows))])
    assert "No answerable questions in the dev split" in str(stop.value)


def test_config_cannot_be_mixed_with_the_old_options(tmp_path, capsys):
    with pytest.raises(SystemExit) as stop:
        run.main(["--config", str(make(tmp_path)), "--split", "holdout"])
    assert stop.value.code == 2 and "without --split" in capsys.readouterr().err


def test_methods_option_narrows_the_default_run_in_the_usual_order(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(run, "run", lambda plan: plan["methods"])
    assert run.main(["--corpus", "squad", "--methods", "hybrid", "BM25"]) == ["BM25", "hybrid"]
    assert run.main(["--corpus", "squad"]) == run.METHODS                    # every method by default, rerank too
    with pytest.raises(SystemExit):
        run.main(["--config", str(make(tmp_path)), "--methods", "BM25"])
    assert "--methods" in capsys.readouterr().err


def test_user_questions_keep_the_split_and_note_windows_line_endings(tmp_path, capsys):
    make(tmp_path, [row(1, *QUESTIONS[0]), row(2, *QUESTIONS[4], split="holdout")])
    (tmp_path / "docs" / "kitchen.txt").write_bytes(DOCS["kitchen.txt"].replace("\n", "\r\n").encode())
    kept = run.user_questions(tmp_path / "questions.jsonl", tmp_path / "docs", "dev")
    assert [q["id"] for q in kept] == ["q1"]
    assert "Windows line endings" in capsys.readouterr().out


def test_a_line_separator_inside_a_json_text_does_not_split_the_row(tmp_path):
    """JSON allows U+2028 / U+2029 / U+0085 unescaped inside text, and json.dumps(ensure_ascii=False) writes them so (the
    question writer saves that way). A row is one line ending in "\\n", as check_questions.py reads it."""
    q = {**row(1, *QUESTIONS[0]), "question": "How often should tomatoes be watered in summer\u0085?"}
    make(tmp_path, [q])
    (tmp_path / "questions.jsonl").write_text(json.dumps(q, ensure_ascii=False) + "\n", encoding="utf-8")
    kept = run.user_questions(tmp_path / "questions.jsonl", tmp_path / "docs", "dev")
    assert [r["question"] for r in kept] == [q["question"]]


def test_a_questions_file_saved_with_a_byte_order_mark_is_read(tmp_path):
    make(tmp_path, [row(1, *QUESTIONS[0])])
    path = tmp_path / "questions.jsonl"
    path.write_bytes(b"\xef\xbb\xbf" + path.read_bytes())
    assert [q["id"] for q in run.user_questions(path, tmp_path / "docs", "dev")] == ["q1"]


def test_groups_follow_the_writer_only_when_the_file_has_several():
    one = [{"source": "hand-written"}, {"source": "hand-written"}]
    two = one + [{"source": "llm-written"}]
    assert run.group_by_source("hr", one)({"source": "hand-written"}) == "hr"
    assert run.group_by_source("hr", two)({"source": "llm-written"}) == "hr llm-written"


def rec(group, n, chunking="structure", method="hybrid", recommended=True, corpus="c"):
    return {"corpus": corpus, "group": group, "n": n, "chunking": chunking, "method": method, "recommended": recommended}


def test_pick_takes_all_questions_by_default_and_the_named_group_when_asked():
    recs = [rec("a", 5), rec("b", 9), rec(run.ALL, 14, method="BM25"), rec("b", 9, method="BM25", recommended=False),
            rec("c", 40, corpus="other")]
    assert run.pick(recs, "c")["group"] == run.ALL                 # not the largest single group, b
    assert run.pick(recs, "c", "a")["group"] == "a" and run.pick(recs, "c", "b")["group"] == "b"
    assert run.pick(recs, "c", "z") is None and run.pick([], "c") is None


def test_without_an_all_group_the_one_group_there_is_picks():
    assert run.pick([rec("tiny", 7)], "c")["group"] == "tiny"
    assert run.pick([rec("b", 7), rec("a", 7)], "c")["group"] == "a"


def test_no_winner_file_when_no_group_is_big_enough_or_the_named_group_has_none(tmp_path, capsys):
    plan = {"corpora": {"c": {}}, "settings": cfg.load(make(tmp_path)), "split": "dev"}
    assert run.export_winner(plan, [], tmp_path) is None
    assert "no question group has 5 or more answerable questions" in capsys.readouterr().out
    plan["settings"]["report"]["pick_group"] = "z"
    assert run.export_winner(plan, [rec("a", 5)], tmp_path) is None
    assert "report.pick_group = \"z\" is not a question group with a recommendation (groups: ['a'])" in capsys.readouterr().out
    assert not (tmp_path / "winning_config.toml").exists()


def test_new_folder_never_reuses_an_earlier_runs_folder(tmp_path):
    first, second, third = (run.new_folder(tmp_path, "2026_dev") for _ in range(3))
    assert [p.name for p in (first, second, third)] == ["2026_dev", "2026_dev_2", "2026_dev_3"]
    assert all(p.is_dir() for p in (first, second, third))


def full_rec(chunking, method, budget, recommended=False, tied=True, cheaper=False):
    return {"corpus": "c", "group": "tiny", "n": 7, "chunking": chunking, "method": method, "budget": budget, "mrr": 0.5,
            "median_ms": 12.0, "gap_to_best": 0.0 if recommended else 0.14, "gap_low": -0.14 if tied else 0.01,
            "gap_high": 0.43 if tied else 0.3, "tied_with_best": tied, "recommended": recommended,
            "cheaper_alternative": cheaper}


def test_winning_config_narrows_the_search_and_says_why_in_its_comments(tmp_path):
    settings = cfg.load(make(tmp_path))
    best = full_rec("structure", "hybrid", 6 / 7, recommended=True)
    recs = [best, full_rec("size-200", "BM25", 5 / 7, cheaper=True), full_rec("size-500", "BM25", 2 / 7, tied=False)]
    other = {**best, "group": "tiny llm-written", "n": 5, "chunking": "size-500", "method": "bge-small", "budget": 0.8}
    text = run.winning_config(settings, best, recs, [other], "dev", tmp_path / "out" / "run1")
    assert "# Recommended: structure chunks + hybrid (keyword + meaning)" in text
    assert "# Score: found within the 2,000-token budget for 86% of these questions; MRR 0.50; 12 ms" in text
    assert "1 other setup not clearly worse" in text and "1 clearly worse" in text
    assert "200-token chunks + keyword (BM25), 71%, behind the best score by +0.14 [-0.14, +0.43], cheaper alternative" in text
    assert 'Question group "tiny llm-written" on its own (5 answerable) picked 500-token chunks + meaning (bge-small), 80%' \
        in text
    path = tmp_path / "win.toml"
    path.write_text(text, encoding="utf-8")
    win = cfg.load(path)
    assert win["search"]["chunkings"] == ["structure"] and win["search"]["methods"] == ["hybrid"]
    assert settings["search"]["chunkings"] == ["size-500", "size-200", "structure"]     # the run's settings untouched


def test_report_k_is_5_unless_5_was_not_asked_for():
    assert run.report_k([1, 3, 5, 10]) == 5 and run.report_k([1, 20]) == 20


def test_the_table_header_for_the_default_ks_is_unchanged(capsys):
    rows = [{"id": f"q{i}", "method": "BM25", "rr": 1.0, "top1": True, "top3": True, "top5": True, "top10": True,
             "fully10": True, "touched10": True, "pieces10": 1.0, "budget": True} for i in range(5)]
    run.print_table("group = x", rows)
    lines = capsys.readouterr().out.splitlines()
    assert lines[2] == ("    method      top 1  top 3  top 5  top 10    MRR  fully  touched  pieces  budget")
    assert lines[3] == ("    BM25         100%   100%   100%    100%   1.00   100%     100%    100%    100%")


def test_other_ks_get_their_own_columns(capsys):
    rows = [{"id": f"q{i}", "method": "BM25", "rr": 0.5, "top2": i < 4, "top20": True, "fully10": True,
             "touched10": True, "pieces10": 1.0, "budget": True} for i in range(5)]
    out = run.print_table("group = x", rows, ks=[2, 20])
    assert "top 2  top 20" in capsys.readouterr().out and out[0]["top2"] == pytest.approx(0.8)


def test_grade_counts_the_ks_and_budget_it_is_given():
    class OneTokenPerCharacter:
        count = staticmethod(len)
        keep_end = staticmethod(lambda text, n: min(n, len(text)))
    gold = {"doc": "N.txt", "start": 2100, "end": 2110}
    question = {"id": "x", "gold": [gold]}
    ranked = [{"doc": "N.txt", "start": 0, "end": 2000, "text": "x" * 2000},
              {"doc": "N.txt", "start": 2000, "end": 4000, "text": "y" * 2000}]
    g = run.grade(question, ranked, OneTokenPerCharacter(), ks=[2], budget=2200)
    assert g["top2"] is True and "top1" not in g and g["budget"] is True
    assert run.grade(question, ranked, OneTokenPerCharacter(), ks=[2], budget=2000)["budget"] is False


# --- pooled keys: graded with when they match the questions file, refused with the reason when not (DECISIONS 2026-11-09) ---
QUICK = ('[corpus]\nname = "tiny"\ndocuments = "docs"\nquestions = "questions.jsonl"\n[report]\nresults_folder = "out"\n'
         '[search]\nchunkings = ["size-500"]\nmethods = ["BM25"]\n')
EXTRA = "Water at the base of the plant in the early morning"


def write_pooled(tmp_path, change=None):
    """questions_pooled.jsonl next to the questions file, as evaluation/pool.py writes it: q1 gains one place. change(rows)
    may spoil it."""
    from evaluation import pool
    rows = [json.loads(line) for line in open(tmp_path / "questions.jsonl", encoding="utf-8")]
    s = DOCS["garden.md"].index(EXTRA)
    place = {"doc": "garden.md", "start": s, "end": s + len(EXTRA), "text": EXTRA, "piece": 1, "origin": pool.JUDGED}
    rows = [pool.pooled_row(r, [place]) if r["id"] == "q1" else r for r in rows]
    if change:
        change(rows)
    (tmp_path / "questions_pooled.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_a_matching_pooled_key_is_graded_with_and_named_in_the_report_and_console(tmp_path, capsys):
    path = make(tmp_path, config=QUICK)
    write_pooled(tmp_path)
    q1, = [q for q in run.config_plan(path)["corpora"]["tiny"]["questions"] if q["id"] == "q1"]
    assert len(q1["gold"]) == 2 and q1["gold"][1]["text"] == EXTRA
    out = run.main(["--config", str(path)])
    line = "Pooled key used: graded with "
    assert line in capsys.readouterr().out
    report = (out / "REPORT.md").read_text(encoding="utf-8")
    assert line in report and "questions_pooled.jsonl instead of" in report
    assert "pooling added 1 place(s) to the keys of 1 of 8 questions" in report
    assert json.loads((out / "settings.json").read_text(encoding="utf-8"))["pooled_keys"][0].startswith(line)


def test_a_pooled_key_that_does_not_match_is_refused_with_the_reason(tmp_path, capsys):
    path = make(tmp_path, config=QUICK)
    write_pooled(tmp_path, lambda rows: rows[1].update(question="Something else?"))
    plan = run.config_plan(path)
    said = capsys.readouterr().out
    assert "Pooled key NOT used" in said and "q2: the question text differs" in said
    assert all(len(q["gold"]) <= 1 for q in plan["corpora"]["tiny"]["questions"])          # the key written in advance
    out = run.run(plan)
    report = (out / "REPORT.md").read_text(encoding="utf-8")
    assert "Pooled key NOT used" in report and "the key written in advance" in report


@pytest.mark.parametrize("spoil, reason", [
    (lambda rows: rows.pop(2), "not the same questions: 1 missing (q3)"),
    (lambda rows: rows.append({**rows[1], "id": "q50"}), "1 extra (q50)"),
    (lambda rows: rows[3].update(expected_answer="Something else."), "q4: expected_answer differ"),
    (lambda rows: rows[0]["gold"][1].update(end=rows[0]["gold"][1]["end"] + 1), "problem(s) by the checker's rules"),
])
def test_every_kind_of_mismatch_is_named(tmp_path, spoil, reason):
    make(tmp_path)
    write_pooled(tmp_path, spoil)
    rows, line = run.pooled_choice(tmp_path / "questions.jsonl", tmp_path / "docs")
    assert line.startswith("Pooled key NOT used") and reason in line
    assert rows == [json.loads(x) for x in open(tmp_path / "questions.jsonl", encoding="utf-8")]


def test_a_pooled_key_that_lost_a_place_of_the_original_key_is_refused(tmp_path):
    first = row(1, *QUESTIONS[0])
    s = DOCS["garden.md"].index(EXTRA)
    spans = [{**first["gold"][0], "text": first["reference_answer"]},
             {"doc": "garden.md", "start": s, "end": s + len(EXTRA), "text": EXTRA}]
    make(tmp_path, [{**first, "gold": spans, "gold_mode": "any"}])
    other = DOCS["garden.md"].index("Raised beds drain faster than ground beds")
    lost = {**first, "gold": [spans[0], {"doc": "garden.md", "start": other, "end": other + 41,
                                         "text": "Raised beds drain faster than ground beds"}], "gold_mode": "any"}
    (tmp_path / "questions_pooled.jsonl").write_text(json.dumps(lost) + "\n", encoding="utf-8")
    rows, line = run.pooled_choice(tmp_path / "questions.jsonl", tmp_path / "docs")
    assert "q1: a place of the original key is missing from the pooled key" in line and len(rows[0]["gold"]) == 2
    assert rows[0]["gold"][1]["text"] == EXTRA


def test_no_pooled_and_the_config_setting_turn_pooled_keys_off_and_say_so(tmp_path, capsys):
    path = make(tmp_path, config=QUICK)
    write_pooled(tmp_path)
    plan = run.config_plan(path, no_pooled=True)
    assert all(len(q["gold"]) <= 1 for q in plan["corpora"]["tiny"]["questions"])
    assert "pooled keys are turned off" in plan["pooled"][0]
    off = QUICK.replace('results_folder = "out"\n', 'results_folder = "out"\nuse_pooled = false\n')
    plan = run.config_plan(make(tmp_path, config=off))
    assert all(len(q["gold"]) <= 1 for q in plan["corpora"]["tiny"]["questions"])
    assert "turned off" in plan["pooled"][0] and "turned off" in capsys.readouterr().out
    with pytest.raises(SystemExit) as stop:
        run.config_plan(make(tmp_path, config=QUICK.replace('results_folder = "out"\n',
                                                            'results_folder = "out"\nuse_pooled = "yes"\n')))
    assert "report.use_pooled must be true or false" in str(stop.value)


def test_without_a_pooled_key_nothing_is_said_and_the_rows_are_the_files(tmp_path):
    make(tmp_path)
    rows, line = run.pooled_choice(tmp_path / "questions.jsonl", tmp_path / "docs")
    assert line is None and rows == [json.loads(x) for x in open(tmp_path / "questions.jsonl", encoding="utf-8")]


def test_the_default_run_reads_a_built_in_files_pooled_key_too(tmp_path, monkeypatch, capsys):
    make(tmp_path)
    write_pooled(tmp_path)
    monkeypatch.setitem(run.CORPORA, "tiny", (tmp_path, ["questions.jsonl"]))
    said = []
    rows = run.load_questions("dev", "tiny", said=said)
    assert len([q for q in rows if q["id"] == "q1"][0]["gold"]) == 2 and said[0].startswith("Pooled key used")
    assert len([q for q in run.load_questions("dev", "tiny", use_pooled=False) if q["id"] == "q1"][0]["gold"]) == 1
    monkeypatch.setattr(run, "run", lambda plan: plan)
    plan = run.main(["--corpus", "tiny", "--no-pooled"])
    assert "turned off" in plan["pooled"][0] and len(plan["corpora"]["tiny"]["questions"][0]["gold"]) == 1
    plan = run.main(["--corpus", "tiny"])
    assert plan["pooled"][0].startswith("Pooled key used") and "Pooled key used" in capsys.readouterr().out
