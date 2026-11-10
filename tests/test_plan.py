# The plan-first path for chained and spread-out questions on fake replies: no API call, no cost (Kanwal, 2026-11-01).
import pytest

pytest.importorskip("pydantic")

from evaluation.writer import plan  # noqa: E402
from evaluation.writer.plan import Plan, Plans  # noqa: E402


def sec(doc, heading, text="", start=0):
    return {"id": f"{doc}{start}", "doc": doc, "start": start, "text": text, "summary": f"about {heading}", "themes": [heading],
            "trail": heading, "heading": heading}


def test_an_authors_link_lands_on_the_linked_heading_or_the_page_start():
    secs = [sec("advanced__events.md", "Events", "See [Bigger](../tutorial/bigger-applications.md#routers-and-tags) and "
                "[Responses](additional-responses.md) and [web](https://x.org/a.md)"),
            sec("tutorial__bigger-applications.md", "Bigger Applications"),
            sec("tutorial__bigger-applications.md", "Routers and tags", start=50),
            sec("advanced__additional-responses.md", "Additional Responses")]
    assert plan.page_links(secs) == {(0, 2), (0, 3)}


def test_a_link_to_a_missing_page_or_the_same_page_is_ignored():
    secs = [sec("a.md", "A", "[gone](nowhere.md) [self](a.md)"), sec("b.md", "B")]
    assert plan.page_links(secs) == set()


def test_groups_start_one_per_file_and_hold_the_best_linked_sections():
    secs = [sec("a.md", "A"), sec("a.md", "A2", start=9), sec("b.md", "B"), sec("c.md", "C"), sec("d.md", "D")]
    links = [(0, 2, "subject_similar"), (0, 3, "entities_overlap"), (0, 3, "subject_similar"), (0, 4, "subject_similar"),
             (1, 2, "entities_overlap"), (0, 1, "subject_similar")]           # same file: never a link
    score = plan.neighbours(secs, links)
    assert 1 not in score[0] and score[0] == {2: 2, 3: 3, 4: 2}
    assert not score[1] and 1 not in score[2]                                # a shared name alone is not enough
    first = next(g for g in plan.make_groups(secs, score, count=10) if g[0] == 0)
    assert first[1:] == [3, 2, 4]                                             # stronger links first, ties by position


def test_a_section_knows_its_own_heading_and_those_above():
    text = "# Files\n\nintro\n\n## Upload\n\nUse it."
    assert plan.own_trail(text, text.index("## Upload")) == "Files > Upload"
    assert plan.own_trail(text, 0) == "Files"


def test_a_section_with_one_related_section_starts_no_group():
    secs = [sec("a.md", "A"), sec("b.md", "B")]
    assert plan.make_groups(secs, plan.neighbours(secs, [(0, 1, "subject_similar")]), count=5) == []


def test_a_plan_must_use_two_to_four_sections_from_two_files():
    secs = [sec("a.md", "A"), sec("a.md", "A2", start=9), sec("b.md", "B"), sec("c.md", "C"), sec("d.md", "D")]
    group = [0, 1, 2, 3, 4]
    ok = Plan(shape="spread", need="ways to send files", sections=[1, 3], gives=["form", "upload"], link="")
    assert plan.valid(ok, group, secs)
    assert not plan.valid(ok.model_copy(update={"sections": [1, 2], "gives": ["x", "y"]}), group, secs)          # one file
    assert not plan.valid(ok.model_copy(update={"sections": [1, 2, 3, 4, 5], "gives": list("abcde")}), group, secs)  # too many
    assert not plan.valid(ok.model_copy(update={"sections": [1, 9]}), group, secs)                                # no such number
    assert not plan.valid(ok.model_copy(update={"gives": ["only one"]}), group, secs)
    assert not plan.valid(ok.model_copy(update={"shape": "chain"}), group, secs)                                  # a chain names its link
    assert plan.valid(ok.model_copy(update={"shape": "chain", "link": "the router object"}), group, secs)


def test_a_planned_spread_question_asks_one_thing_within_the_word_limit():
    secs = [sec("a.md", "A"), sec("b.md", "B")]
    ok = Plan(shape="spread", need="What kinds of paid leave can employees take?", sections=[1, 2], gives=["a", "b"], link="")
    assert plan.valid(ok, [0, 1], secs)
    assert not plan.valid(ok.model_copy(update={"need": "How do I claim expenses, and who approves overtime?"}), [0, 1], secs)
    assert not plan.valid(ok.model_copy(update={"need": " ".join(["word"] * (plan.NEED_WORDS + 1)) + "?"}), [0, 1], secs)


def test_the_planner_sees_worked_examples_with_their_passages():
    secs = [sec("a.md", "A"), sec("b.md", "B")]
    seen = []
    plan.plan_groups([[0, 1]], secs, lambda system, user, schema: seen.append(user))
    assert seen[0].count("GOOD example") == 2 and seen[0].count("BAD example") == 2 and "Part 1 (page 1)" in seen[0]


def test_planning_keeps_valid_plans_in_the_planned_order_and_counts_the_rest():
    secs = [sec("a.md", "A", "text A"), sec("b.md", "B", "text B"), sec("c.md", "C", "text C")]
    seen = []

    def ask(system, user, schema):
        seen.append(user)
        return Plans(plans=[Plan(shape="chain", need="use the router", sections=[3, 1], gives=["makes it", "uses it"], link="router"),
                            Plan(shape="spread", need="x", sections=[1], gives=["a"], link="")])
    plans, rejected = plan.plan_groups([[0, 1, 2]], secs, ask)
    assert rejected == 1 and len(plans) == 1
    assert plans[0]["contexts"] == ["text C", "text A"] and plans[0]["docs"] == ["c.md", "a.md"]
    assert "about A" in seen[0] and "text A" not in seen[0]                   # the planner reads summaries, never the full text


def test_a_comparison_plan_names_two_sections_in_two_files_and_its_point():
    secs = [sec("a.md", "A"), sec("b.md", "B"), sec("c.md", "C")]
    ok = Plan(shape="comparison", need="Do both annual and sick leave need a manager's approval?", sections=[1, 2],
              gives=["annual: yes", "sick: no"], link="manager's approval")
    assert plan.valid(ok, [0, 1, 2], secs)
    assert not plan.valid(ok.model_copy(update={"sections": [1, 2, 3], "gives": list("abc")}), [0, 1, 2], secs)   # exactly two
    assert not plan.valid(ok.model_copy(update={"link": ""}), [0, 1, 2], secs)                                  # names its point
    assert not plan.valid(ok.model_copy(update={"need": "How does annual leave work, and how is sick leave paid?"}), [0, 1, 2], secs)
    longer = " ".join(["word"] * (plan.NEED_WORDS + 3)) + "?"                    # two names take words: allowed for a comparison
    assert plan.valid(ok.model_copy(update={"need": longer}), [0, 1, 2], secs)
    assert not plan.valid(ok.model_copy(update={"need": " ".join(["word"] * (plan.COMPARE_WORDS + 1)) + "?"}), [0, 1, 2], secs)


def test_comparison_planning_asks_for_one_closed_point_and_keeps_only_comparisons():
    secs = [sec("a.md", "A"), sec("b.md", "B")]
    seen = []

    def ask(system, user, schema):
        seen.append(user)
        return Plans(plans=[Plan(shape="comparison", need="Do both A and B allow it?", sections=[1, 2], gives=["a", "b"], link="allowed"),
                            Plan(shape="spread", need="What are the ways?", sections=[1, 2], gives=["a", "b"], link="")])
    plans, _ = plan.plan_groups([[0, 1]], secs, ask, shape="comparison")
    assert [p["shape"] for p in plans] == ["comparison"]
    assert "one specific point" in seen[0] and "never an open 'how do they differ'" in seen[0] and "GOOD example" not in seen[0]
    assert "Never compare two of the documents' own worked examples" in seen[0]


def test_planning_stops_asking_once_the_budget_is_spent():
    secs = [sec("a.md", "A"), sec("b.md", "B")]
    calls = []
    plans, _ = plan.plan_groups([[0, 1]], secs, lambda *a: calls.append(1), over=lambda: True)
    assert plans == [] and calls == []


def test_example_questions_are_dev_rows_answered_from_several_files():
    import json
    rows = {json.loads(l)["question"]: json.loads(l) for l in open(plan.QUESTIONS, encoding="utf-8")}
    shown = plan.spread_examples()
    assert shown and all(rows[q]["split"] == "dev" for q in shown)
    assert rows[shown[0]]["source"] == "hand-written"


def test_one_file_gives_a_group_at_most_its_share():
    secs = [sec("a.md", "A")] + [sec("b.md", f"B{k}", start=k) for k in range(6)] + [sec("c.md", "C")]
    links = [(0, j, "subject_similar") for j in range(1, 8)]
    group = plan.make_groups(secs, plan.neighbours(secs, links), count=1)[0]
    assert sum(secs[j]["doc"] == "b.md" for j in group) == plan.PER_FILE and 7 in group
