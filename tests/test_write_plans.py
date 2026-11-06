# Writing planned and blind questions on fake writer replies: no API call, no cost. Needs the writer environment.
import asyncio
import random

import pytest

pytest.importorskip("ragas")

from evaluation.writer import generate as g             # noqa: E402
from evaluation.writer.recipes import MIX, RECIPES      # noqa: E402

BY_NAME = {r.name: r for r in RECIPES}


class FakeLLM(g.WriterLLM):
    """Answers by the reply type asked for, and keeps every prompt it was sent."""
    def __init__(self, found=None):
        self.prompts, self.found = [], found

    async def agenerate(self, prompt, response_model):
        self.prompts.append(prompt)
        if response_model is g.BlindQuestion:
            return g.BlindQuestion(query="What ways are there to send files?")
        if response_model is g.Found:
            return self.found
        return g.Written(skip=False, query="How do I add the router to my app?", answer="Include it.", quote="a || b",
                         absent_part="", search_terms=[], excluded="", trap_quote="", link_quotes=["a", "b"])


def found(*parts, answered=True):
    return g.Found(answered=answered, answer="Use a form or an upload.", parts=[g.FoundPart(passage=p, quote=q) for p, q in parts])


def test_a_blind_question_keeps_only_the_sections_that_answer_it():
    row, why = g.blind_row("q?", found((3, "upload"), (1, "form"), (3, "more")), ["form here", "other", "upload here"], {"recipe": "blind"})
    assert why == "written" and row["contexts"] == ["form here", "upload here"] and row["link_quotes"] == ["form", "upload"]


def test_a_blind_question_answered_in_one_section_or_not_at_all_is_counted_not_kept():
    assert g.blind_row("q?", found((2, "x")), ["a", "b"], {"recipe": "blind"})[1] == "answered from one section"
    assert g.blind_row("q?", found((1, "x"), (2, "y"), answered=False), ["a", "b"], {"recipe": "blind"})[1] == "not answered by these sections"
    assert g.blind_row("q?", None, ["a", "b"], {"recipe": "blind"})[0]["skip"]


def test_planned_and_blind_rows_are_written_from_the_full_sections():
    plans = [{"persona": "New developer", "shape": "chain", "need": "use the router", "link": "router", "gives": ["makes", "uses"],
              "contexts": ["FULL TEXT A", "FULL TEXT B"]}]
    text = {"1": "form here", "2": "upload here"}
    trail = {"1": "Forms > Sending", "2": "Files > Upload"}
    llm = FakeLLM(found((1, "form"), (2, "upload")))
    rows, outcomes = asyncio.run(g.write_plans_and_blind(llm, BY_NAME, plans, [["1", "2"]], text, trail, random.Random(1)))
    planned, blind = rows
    assert planned["recipe"] == "planned-chain" and planned["contexts"] == ["FULL TEXT A", "FULL TEXT B"]
    assert blind["recipe"] == "blind" and blind["contexts"] == ["form here", "upload here"]
    assert outcomes == ["planned-chain: written", "blind: written"]
    asked = next(p for p in llm.prompts if "only the headings" in p)
    assert "Forms > Sending" in asked and "form here" not in asked           # the blind question never sees the text
    written = next(p for p in llm.prompts if "use the router" in p)
    assert "FULL TEXT A" in written and "FULL TEXT B" in written


def test_the_test_recipes_stay_out_of_a_normal_build():
    assert all(MIX[r.name] == 0 for r in RECIPES if r.link in g.OUTSIDE_BUILD)
    assert sum(MIX.values()) == 105


def test_composed_questions_are_written_with_the_rule_for_their_kind():
    from evaluation.writer import compose as c

    class ComposeLLM(FakeLLM):
        async def agenerate(self, prompt, response_model):
            self.prompts.append(prompt)
            return c.Composed(skip=False, query="Where was the author of Silent River born?", description="the author of Silent River")
    q1 = {"query": "Who wrote Silent River?", "answer": "Jane Holt.", "span": {"text": "written by Jane Holt"}}
    q2 = {"query": "Where was Jane Holt born?", "answer": "Lisbon.", "span": {"text": "born in Lisbon"}}
    links = [{"kind": "chain", "persona": "New developer", "words": "Jane Holt", "pieces": [q1, q2]},
             {"kind": "spread", "persona": "New developer", "need": "learn about her", "pieces": [q1, q2]}]
    llm = ComposeLLM()
    rows = asyncio.run(c.write_all(links, llm, random.Random(1)))
    assert [r["query"] for r in rows] == ["Where was the author of Silent River born?", "learn about her"] and rows[0]["pieces"] == [q1, q2]
    assert len(llm.prompts) == 1                                     # the planner already wrote the spread question
    chain = llm.prompts[0]
    assert "Rewrite question 2" in chain and "Question 2: Where was Jane Holt born?" in chain
    assert "Lewiston" in chain or "Hefferline" in chain or "Rovelli" in chain or "Schmeichel" in chain    # real chain examples
    assert chain.count("BAD example") == 2
