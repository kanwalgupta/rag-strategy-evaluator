# The results page: small fake results folders in tmp_path, nothing paid. Each test checks that a number on the page is
# the number in the source file, formatted as the page formats it.
import csv
import json
import re

import pytest

from evaluation import site

SETUPS = [("structure", "bge-small"), ("size-500", "BM25")]


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def rec(chunking, method, budget, gap, low, high, recommended, tied):
    return {"corpus": "fastapi", "group": "FastAPI hand-written", "n": 4, "chunking": chunking, "method": method,
            "budget": budget, "mrr": 0.3622, "median_ms": 25.17, "ms_low": 21.4, "ms_high": 26.4, "times_faster": 1.0,
            "gap_to_best": gap, "gap_low": low, "gap_high": high, "tied_with_best": tied, "recommended": recommended,
            "cheaper_alternative": False}


def pq(corpus, group, chunking, method, qid, top5, budget):
    return {"corpus": corpus, "chunking": chunking, "id": qid, "group": group, "kind": "", "tags": "", "shape": "one place",
            "where": "text", "method": method, "ms": 1.0, "top1": False, "top3": False, "top5": top5, "top10": top5,
            "rr": 0.0, "fully10": False, "touched10": False, "pieces10": 0.0, "budget": budget, "rank": ""}


@pytest.fixture
def search_run(tmp_path):
    folder = tmp_path / "results" / "2026-11-09_104147_dev"
    folder.mkdir(parents=True)
    (folder / "settings.json").write_text(json.dumps({
        "split": "dev", "corpora": ["squad", "fastapi"], "budget_tokens": 2000, "budget_tokenizer": "gpt-4o-mini",
        "embedding_model": "BAAI/bge-small-en-v1.5", "bootstrap": "paired", "grading_check_corpora": ["squad"],
        "run_at": "2026-11-09 10:41"}), encoding="utf-8")
    write_csv(folder / "recommendation.csv", [
        rec("structure", "bge-small", 0.75, 0.0, 0.0, 0.0, True, True),
        rec("size-500", "BM25", 0.25, 0.5, 0.0499, 1.0, False, False)])
    rows = []
    for i, (top5, budget) in enumerate([(True, True), (True, True), (False, True), (False, False)]):
        rows.append(pq("fastapi", "FastAPI hand-written", "structure", "bge-small", f"fa-{i}", top5, budget))
        rows.append(pq("fastapi", "FastAPI hand-written", "size-500", "BM25", f"fa-{i}", False, i == 0))
    for i in range(3):                                # grading check: 2 of 3 found by BM25, random is never shown
        rows.append(pq("squad", "SQuAD", "size-500", "BM25", f"sq-{i}", True, i < 2))
        rows.append(pq("squad", "SQuAD", "size-500", "random", f"sq-{i}", False, False))
    write_csv(folder / "per_question.csv", rows)
    write_csv(folder / "speed.csv", [
        {"corpus": c, "chunking": "size-500", "method": m, "median_ms": ms, "fastest_round_ms": ms - 1,
         "slowest_round_ms": ms + 2, "p99_ms": ms + 5, "rounds": 5}
        for c, m, ms in [("fastapi", "BM25", 4.4488), ("fastapi", "random", 0.2), ("squad", "BM25", 2.7)]])
    return folder


def answer(qid, chunking, method, answerable=True, found=True, cost=0.001):
    return {"id": qid, "question": "q", "kind": "fact", "tags": [], "answerable": answerable, "chunking": chunking,
            "method": method, "found": found if answerable else None, "passages": [], "model": "gpt-4o-mini-2024-07-18",
            "prompt": "answer_v1.txt", "answer": "a", "cost": cost}


def verdict_line(item, qid, faithful, correct):
    return json.dumps({"item": item, "id": qid, "setup": "x",
                       "verdict": {"item": item, "model": "gemini-4-argon", "faithful": faithful, "correct": correct}})


@pytest.fixture
def scores_run(tmp_path):
    answers = tmp_path / "results" / "answers" / "2026-11-07_fastapi_dev"
    answers.mkdir(parents=True)
    rows = [answer("fa-1", "size-500", "BM25"), answer("fa-2", "size-500", "BM25", cost=0.002),
            answer("fa-1", "structure", "hybrid"), answer("fa-2", "structure", "hybrid", answerable=False)]
    (answers / "answers.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    folder = tmp_path / "results" / "2026-11-09_153031_answer_scores"
    folder.mkdir()
    (folder / "REPORT.md").write_text("# Answer scores per setup\n\nAnswers: `results/answers/2026-11-07_fastapi_dev` "
                                      "(4 answers)\n", encoding="utf-8")
    lines = [verdict_line(1, "fa-1", "yes", "correct"), verdict_line(2, "fa-2", "no", "correct"),
             verdict_line(3, "fa-1", "yes", "partly"),
             verdict_line(3, "fa-1", "yes", "correct")]              # a later line for the same item wins
    half = verdict_line(4, "fa-2", "yes", "correct")[:30]            # a run still writing: an unfinished last line
    (folder / "verdicts.jsonl").write_text("\n".join(lines) + "\n" + half, encoding="utf-8")
    return folder


def cell_after(page, label):
    """The cells of the first table row whose first cell is `label`."""
    row = re.search(r"<tr><td>" + re.escape(label) + r"</td>(.*?)</tr>", page)
    return re.findall(r"<td>(.*?)</td>", row.group(1))


# ---------- formatting ----------

def test_pct_matches_report_formatting():
    assert site.pct(0.65) == "65%" and site.pct(0.785) == f"{0.785:.0%}" and site.pct(None) == "-"
    assert site.pct(1 / 3) == "33%"


def test_points_signed_and_never_minus_zero():
    assert site.points(0.05) == "+5" and site.points(-0.08) == "-8" and site.points(0.0) == "0"
    assert site.points(-0.004) == "0" and site.points(0.0499) == "+5"
    assert site.gap_text(0.1, 0.0, 0.25) == "+10 [0 to +25]"


def test_other_formats():
    assert site.ms(4.4488) == "4 ms" and site.ms(0.2) == "0.2 ms"
    assert site.dollars(0.28) == "$0.28" and site.tokens(2000) == "2,000"
    assert site.folder_label("C:/x/results/2026-11-09_dev") == "results/2026-11-09_dev"
    assert site.split_setup("size-500 + BM25") == ("size-500", "BM25")


def test_complete_lines_drops_an_unfinished_last_line(tmp_path):
    p = tmp_path / "v.jsonl"
    p.write_text('{"a": 1}\n\n{"b": 2}\n{"c"', encoding="utf-8")
    assert site.complete_lines(p) == ['{"a": 1}', '{"b": 2}']
    assert site.complete_lines(tmp_path / "missing.jsonl") == []


# ---------- search runs ----------

def test_read_search_takes_numbers_from_the_files(search_run):
    run = site.read_search(search_run)
    g, = run["groups"]
    best, bm25 = g["setups"]
    assert (g["n"], best["budget"], best["recommended"], bm25["tied"]) == (4, 0.75, True, False)
    assert best["top5"] == 0.5                        # 2 of the 4 per-question rows have top5 True
    assert [s["method"] for s in run["speed"]] == ["BM25"]  # random and the grading-check corpus left out
    check, = run["check"]
    assert check["groups"][0]["budget"][("size-500", "BM25")] == pytest.approx(2 / 3)
    assert ("size-500", "random") not in check["configs"]


def test_the_all_group_of_a_config_run_gets_its_top_5_from_every_question(search_run):
    """A config run with several groups adds an "all" group to recommendation.csv; per_question.csv rows carry their own
    group, never "all", so its Top 5 is read from every question of the corpus."""
    recs = list(csv.DictReader(open(search_run / "recommendation.csv", encoding="utf-8")))
    write_csv(search_run / "recommendation.csv", recs + [{**r, "group": "all"} for r in recs])
    g = next(g for g in site.read_search(search_run)["groups"] if g["group"] == "all")
    assert g["setups"][0]["top5"] == 0.5                  # the same 4 questions: 2 with top5 True


def test_page_numbers_equal_the_source(search_run, tmp_path):
    page = site.build([search_run], [], tmp_path / "site").read_text(encoding="utf-8")
    recs = list(csv.DictReader(open(search_run / "recommendation.csv", encoding="utf-8")))
    for r in recs:
        cells = cell_after(page, site.setup_name(r["chunking"], r["method"]))
        assert cells[0] == f"{float(r['budget']):.0%}"
        assert cells[2] == f"{float(r['mrr']):.2f}"
    assert cell_after(page, site.setup_name("size-500", "BM25"))[3] == "+50 [+5 to +100]"
    assert cell_after(page, site.setup_name("size-500", "BM25"))[4] == "clearly worse"
    assert cell_after(page, site.setup_name("structure", "bge-small"))[1] == "50%"     # top 5 from per_question.csv
    assert "4 ms (3 ms to 6 ms)" in page                                             # speed.csv, rounded
    assert "67%" in page                                                             # the SQuAD grading check
    assert "2,000 tokens" in page


def test_page_names_its_sources_and_needs_no_script(search_run, scores_run, tmp_path):
    page = site.build([search_run], [scores_run], tmp_path / "site").read_text(encoding="utf-8")
    assert "results/2026-11-09_104147_dev/recommendation.csv" in page
    assert "results/2026-11-09_153031_answer_scores/verdicts.jsonl" in page
    assert "results/answers/2026-11-07_fastapi_dev" in page
    assert "<script" not in page and "http://" not in page and "https://" not in page
    assert str(tmp_path) not in page                  # no local absolute path leaks onto the page
    assert 'name="viewport"' in page and "prefers-color-scheme:dark" in page
    assert page.count("<svg") == 1
    assert "\r" not in page


def test_impact_line_reads_the_default_setups_gap_from_the_files(search_run, tmp_path):
    page = site.build([search_run], [], tmp_path / "site").read_text(encoding="utf-8")
    impact = re.search(r'<p class="impact">(.*?)</p>', page).group(1)
    assert impact.startswith("On the FastAPI docs (dev questions), the common default, keyword search (BM25) on "
                             "500-token chunks, ")
    assert "found 50 points fewer answers than the best setup in the one question group" in impact  # gap_to_best 0.5
    assert page.index('class="impact"') < page.index("<h2>")             # up front, before the first section


def test_impact_line_says_so_when_the_default_cannot_be_told_apart(search_run):
    run = site.read_search(search_run)
    for g in run["groups"]:
        for s in g["setups"]:
            s["tied"] = True
    line, = site.impact_line(run)
    assert "could not be told apart from the best setup in the one question group scored here." in line


def test_impact_line_counts_only_the_groups_clearly_behind():
    def group(gap, tied):
        return {"setups": [{"chunking": "size-500", "method": "BM25", "gap": gap, "tied": tied}]}
    run = {"groups": [group(0.2, False), group(0.1, True), group(0.136, False)]}
    line, = site.impact_line(run)
    assert "found 14 to 20 points fewer answers than the best setup in 2 of 3 question groups" in line
    assert site.impact_line({"groups": [{"setups": [{"chunking": "structure", "method": "BM25"}]}]}) == []
    run["groups"].append({"setups": [{"chunking": "structure", "method": "BM25"}]})   # a group without the default
    line, = site.impact_line(run)
    assert "in 2 of 3 question groups" in line and "1 other question group did not run it." in line


def test_impact_line_never_prints_a_real_gap_as_0_points():
    run = {"groups": [{"setups": [{"chunking": "size-500", "method": "BM25", "gap": 0.004, "tied": False}]}]}
    line, = site.impact_line(run)
    assert "found under 1 points" in line and "found 0 points" not in line


def test_name_and_links_appear_only_when_given(search_run, tmp_path):
    plain = site.build([search_run], [], tmp_path / "a").read_text(encoding="utf-8")
    assert 'class="by"' not in plain and "https://" not in plain
    page = site.build([search_run], [], tmp_path / "b", author="A. Person",
                      links=[("GitHub", "https://github.com/someone")]).read_text(encoding="utf-8")
    assert '<p class="by">By A. Person · <a href="https://github.com/someone">GitHub</a></p>' in page
    assert page.index("AutoRAG") > page.index("<h2>")                    # related work at the bottom, not up front


def test_link_argument_needs_a_label_and_a_web_address():
    assert site.link_arg("GitHub=https://github.com/x") == ("GitHub", "https://github.com/x")
    assert site.link_arg(" GitHub = https://github.com/x ") == ("GitHub", "https://github.com/x")
    for bad in ["https://github.com/x", "=https://x.org", "GitHub=github.com/x"]:
        with pytest.raises(Exception):
            site.link_arg(bad)


# ---------- answer scores ----------

def test_read_answers_uses_answer_scores_and_skips_the_unfinished_line(scores_run):
    a = site.read_answers(scores_run)
    assert a["answers_label"] == "results/answers/2026-11-07_fastapi_dev"
    assert (a["rows"], a["judged"]) == (4, 3)         # item 4's line is unfinished: not judged yet
    bm = next(s for s in a["tables"][None] if s["setup"] == "size-500 + BM25")
    hy = next(s for s in a["tables"][None] if s["setup"] == "structure + hybrid")
    assert (bm["judged"], bm["good"], bm["faithful"]) == (2, 0.5, 0.5)
    assert (hy["judged"], hy["good"], hy["correct"]) == (1, 1.0, 1.0)   # the later line for item 3 won
    assert a["writer_cost"] == pytest.approx(0.005) and a["judge_spend"] == 0
    assert a["judges"] == ["gemini-4-argon"] and a["writers"] == ["gpt-4o-mini-2024-07-18"]
    assert a["repeat"] is None


def test_only_the_setups_that_were_answered_are_listed(scores_run):
    """A full-mode run may compare fewer than nine setups (a config's methods); a setup with no answers is not a row."""
    a = site.read_answers(scores_run)
    assert [s["setup"] for s in a["tables"][None]] == ["size-500 + BM25", "structure + hybrid"]
    assert all(len(t) == 2 for t in a["tables"].values())


def test_three_judgments_per_answer_are_not_reported_as_unmeasured(search_run, scores_run, tmp_path):
    """With 3 judgments per answer there is no repeat check by design; the page must not say stability is unmeasured."""
    lines = [json.dumps({"item": i, "id": "x", "setup": "x", "verdict": {"item": i, "model": "gemini-4-argon",
                         "faithful": "yes", "correct": "correct", "same_every_run": True, "runs": [{}, {}, {}]}})
             for i in (1, 2, 3, 4)]
    (scores_run / "verdicts.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (scores_run / "repeat_check.json").write_text(json.dumps({"n": 0, "faithful_match": None, "correct_match": None}),
                                                   encoding="utf-8")
    page = site.build([search_run], [scores_run], tmp_path / "site").read_text(encoding="utf-8")
    assert "no answers judged a second time yet" not in page
    assert "every answer was judged 3 times and the majority counts" in page


def test_a_search_run_with_no_group_big_enough_still_builds(search_run, tmp_path):
    (search_run / "recommendation.csv").write_text("\n", encoding="utf-8")       # every group under 5 questions
    page = site.build([search_run], [], tmp_path / "site").read_text(encoding="utf-8")
    assert "<h2>Limits</h2>" in page


def test_a_gap_wholly_below_0_is_not_called_luck():
    """Possible with missing verdicts (answer_scores.compare_to_best): the other setup did better on the shared questions."""
    a = {"rows": 2, "judged": 2, "writers": [], "judges": [], "tables": {None: [], True: [], False: []},
         "best": "size-500 + BM25", "repeat": None, "runs": 1, "label": "x", "answers_label": "y",
         "gaps": [{"setup": "structure + hybrid", "questions": 10, "gap": -0.4, "low": -0.7, "high": -0.1,
                   "clearly_worse": False}]}
    page = "".join(site.answers_section(a))
    assert "better on these questions" in page and "could be luck" not in page


def test_answers_source_prefers_run_json(scores_run):
    (scores_run / "run.json").write_text(json.dumps({"answers": "results/answers/other"}), encoding="utf-8")
    assert site.answers_source(scores_run) == "results/answers/other"


def test_answer_numbers_on_the_page(search_run, scores_run, tmp_path):
    page = site.build([search_run], [scores_run], tmp_path / "site").read_text(encoding="utf-8")
    answer_cells = cell_after(page.split("<h2>Answer quality")[1], site.setup_name("size-500", "BM25"))
    assert answer_cells[:3] == ["2 of 2", "50%", "100%"]   # judged, good, correct
    assert "Incomplete: 3 of 4 answers have a verdict" in page
    assert "$0.01" in page                                # writer cost 0.005 rounded as dollars
    assert "no answers judged a second time yet" in page
