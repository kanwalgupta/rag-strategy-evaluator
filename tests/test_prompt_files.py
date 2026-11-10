# The question writer's prompts live in versioned files under prompts/ (DECISIONS section 4). Moving them out of the code must not
# change one character a model receives. Every path that builds a prompt is run here on real FastAPI rows and sections with fake
# replies (no API call, no cost), and each message is compared with the one the code built before the move:
# tests/fixtures/writer_prompts.json, captured from the old code with WRITE_PROMPT_FIXTURE=1. A changed prompt is a new file and a
# new fixture, never an edit. The RAGAS writing prompts need the writer environment and are skipped elsewhere; the rest run
# everywhere, with stand-ins for the two client libraries when they are not installed (only their constructors are used here).
import asyncio
import importlib
import importlib.util
import json
import os
import random
import sys
import types
import typing
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent.parent
FIXTURE = ROOT / "tests" / "fixtures" / "writer_prompts.json"
WRITE = os.environ.get("WRITE_PROMPT_FIXTURE") == "1"
WRITER_MODULES = ["evaluation.writer.mark", "evaluation.writer.key_test", "evaluation.writer.jev_bands", "evaluation.writer.jev_scan",
                  "evaluation.writer.jev_sufficient", "evaluation.writer.compose", "evaluation.writer.final_check",
                  "evaluation.writer.plan", "evaluation.writer.examples", "evaluation.writer.recipes", "evaluation.pool"]


class Question:
    """Stand-in for typesafe_sdk's Choice and Noul: keeps what it is given."""
    def __init__(self, **k):
        self.__dict__.update(k)


def stand_in(name):
    m = types.ModuleType(name)
    if name == "anthropic":
        m.Anthropic = lambda **k: None
        m.APIError = type("APIError", (Exception,), {})
    else:
        m.Choice = type("Choice", (Question,), {})
        m.Noul = type("Noul", (Question,), {})
        m.AsyncTypeSafeClient = m.TypeSafeClient = object
    return m


@pytest.fixture(scope="module")
def m():
    if os.environ.get("WRITER_CORPUS", "fastapi") != "fastapi":
        pytest.skip("the fixture was captured on the FastAPI documents")
    added = []
    for name in ("anthropic", "typesafe_sdk"):
        try:
            importlib.import_module(name)
        except ImportError:
            sys.modules[name] = stand_in(name)
            added.append(name)
    mods = {name.rsplit(".", 1)[1]: importlib.import_module(name) for name in WRITER_MODULES}
    yield SimpleNamespace(**mods)
    if added:                                   # later tests must not see modules built on the stand-ins
        for name in added + [n for n in WRITER_MODULES if n.endswith(("mark", "key_test", "jev_bands", "jev_scan", "jev_sufficient"))]:
            sys.modules.pop(name, None)
            if name.startswith("evaluation.writer."):
                delattr(sys.modules["evaluation.writer"], name.rsplit(".", 1)[1])


def question(q):
    """A Choice or Noul as plain data: what JEV is asked."""
    out = {"type": type(q).__name__, "instructions": q.instructions}
    if getattr(q, "criteria", None) is not None:
        out["criteria"] = list(q.criteria.items())
    return out


class Pool:
    map = staticmethod(lambda f, xs: [f(x) for x in xs])


@pytest.fixture(scope="module")
def d(m):
    corpus, secs = m.mark.load_corpus()
    rows = {r["id"]: r for r in map(json.loads, open(ROOT / "evaluation" / "fastapi" / "questions.jsonl", encoding="utf-8"))}

    def home(g):
        return next(s for s in secs if s["doc"] == g["doc"] and s["start"] <= g["start"] < s["end"])

    def homes(gold):
        return list({(s["doc"], s["start"]): s for s in map(home, gold)}.values())

    def spans(gold):
        return [{k: g[k] for k in ("doc", "start", "end", "text")} for g in gold]
    r8, r2, r7 = rows["fa-008"], rows["fa-002"], rows["fa-007"]
    first2 = [next(g for g in r2["gold"] if g["piece"] == p) for p in (1, 2)]
    h2 = homes(first2)
    old = next(s for s in secs if m.mark.OUTDATED.search(s["text"]))
    return SimpleNamespace(
        corpus=corpus, secs=secs, rows=rows, texts=[s["text"] for s in secs],
        row8={"query": r8["question"], "answer": r8["expected_answer"]}, spans8=spans(r8["gold"]), home8=homes(r8["gold"]),
        row2={"query": r2["question"], "answer": r2["expected_answer"]}, spans2=spans(first2), home2=h2,
        row7={"query": r7["question"], "answer": r7["expected_answer"]}, spans7=spans(r7["gold"]), home7=homes(r7["gold"]),
        others=[secs[10], secs[57], secs[203], secs[340]], old=old,
        old_span={"doc": old["doc"], "start": old["start"], "end": old["start"] + 80, "text": old["text"][:80]})


# ---------- fake replies ----------

def quote_in(user, texts):
    """A quote a fake judge can give: the opening words of the first known section the prompt shows."""
    for t in texts:
        if t in user:
            return t.strip()[:60]
    return ""


def build(schema, user, texts, no=()):
    """A reply that says yes to everything (except where a rule says no), with real quotes, so the checks run on to the end."""
    say = not any(s in user for s in no)
    quote = quote_in(user, texts)
    vals = {}
    for name, f in schema.model_fields.items():
        a = f.annotation
        if a is bool:
            vals[name] = say
        elif a is int:
            vals[name] = 1
        elif a is str:
            vals[name] = ("TRUE" if name == "verdict" else quote if "quote" in name else "A" if name == "letter"
                          else "Use the documented way." if name in ("answer", "expected_answer", "fact") else "")
        elif typing.get_origin(a) is list:
            inner = typing.get_args(a)[0]
            vals[name] = ([quote] if inner is str and quote else [] if inner in (str, int)
                          else [build(inner, user, texts, no)] if name not in ("plans", "pairs", "missing", "unneeded", "bad_copies") else [])
        else:
            vals[name] = None
    return schema(**vals)


def fake_ask(mp, d, target=None, no=()):
    """Replaces target.ask (when given) and returns (calls, ask): every (system, user, reply type, model, effort) it was sent."""
    calls = []

    def ask(system, user, schema, model=None, effort=None):
        calls.append([system, user, schema.__name__, model, effort])
        return build(schema, user, d.texts, no)
    if target is not None:
        mp.setattr(target, "ask", ask)
    return calls, ask


class FakeJev:
    """JEV's async client: records what each call asks, then fails, so the code's own fallback score is used."""
    def __init__(self, log):
        self.log = log

    def __call__(self):
        return self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

    async def system_one(self, state, questions):
        self.log.append({"state": state, "questions": {k: question(v) for k, v in questions.items()}})
        raise RuntimeError("no call in tests")


def jev_for(mp, m, log, kind="how-to"):
    mp.setattr(m.mark, "AsyncTypeSafeClient", FakeJev(log))

    def system_one(state, questions):
        log.append({"state": state, "questions": {k: question(v) for k, v in questions.items()}})
        said = "comparison" if "different" in state["question"] else kind
        return SimpleNamespace(answers={"kind": SimpleNamespace(choice=said)})
    mp.setattr(m.mark, "jev", SimpleNamespace(system_one=system_one))


def no_scans(mp, m, d):
    mp.setattr(m.mark, "jev_bands", lambda q, secs: (d.others[:2], d.others[2:3]))
    mp.setattr(m.mark, "jev_pages", lambda what, secs, skip=(): d.others[:3])
    mp.setattr(m.mark, "help_scores", lambda q, secs: [((i * 37) % 101) / 100 for i in range(len(secs))])


# ---------- cases: each runs prompt-building code and returns everything a model would have been sent ----------

def case_mark_fixed_texts(m, d, mp):
    k = m.mark
    return [k.READER_STANDARD, k.ASK, question(k.KIND), question(k.HELPS)]


def case_mark_jev_calls(m, d, mp):
    log = []
    jev_for(mp, m, log, kind="fact")
    m.mark.help_cache.clear()
    m.mark.jev_pages(d.row8["query"], d.others)
    m.mark.help_scores(d.row2["query"], d.others)
    m.mark.kind_of("What does the response model do?")
    m.mark.help_cache.clear()
    return log


def case_mark_checks(m, d, mp):
    calls, _ = fake_ask(mp, d, m.mark, no=("Can a reader answer it from passage B",))
    k, row8, row2 = m.mark, d.row8, d.row2
    k.solve(row8, d.home8)
    k.alone_answers(row2, d.home2)
    k.expected(row8, d.spans8[:2])
    k.reader_check(row8["query"], row8["answer"], d.spans8[:2])
    k.reader_check(row8["query"], row8["answer"], [])
    k.drop_unneeded(row2, d.spans2)
    k.natural_pair(row2, d.home2)
    k.real_comparison(row2, d.home2)
    k.asks_for_items(row8["query"])
    k.stands_alone(d.spans8[0])
    k.widen(row8, {**d.spans8[0], "text": "This means " + d.spans8[0]["text"]}, d.home8, d.corpus)
    k.other_answers(row8, d.spans7, Pool)
    k.outdated(row8, d.old_span, [d.old], d.corpus)
    k.real_chain(row2, d.home2)
    k.real_order(row2, d.home2)
    k.complete(row8, row8["answer"], d.spans8[:1], d.home8, d.corpus)
    k.whole_copies(row8, row8["answer"], d.spans7, Pool)
    k.piece_copies(row8, d.spans8[0], d.spans8[1:3] + [{**d.spans7[0], "text": "It " + d.spans7[0]["text"]}], Pool, d.secs, row8["answer"])
    k.piece_copies(row2, d.spans2[0], d.spans2[1:], Pool, d.secs, row2["answer"], fact="One plain fact.")
    k.real_question(row8)
    return calls


def case_mark_exclusion_and_traps(m, d, mp):
    calls, _ = fake_ask(mp, d, m.mark)
    k, by = m.mark, {r.name: r for r in m.recipes.RECIPES}
    trap = d.home7[0]["text"][:120]
    row = {**d.row7, "excluded": "pip", "trap_quote": trap}
    k.real_exclusion(row, by["exclusion-claim"], d.spans8[:1])
    k.real_exclusion(row, by["exclusion-elsewhere"], d.spans8[:1])
    k.trap_proof({**row, "trap_quote": d.old["text"][:50]}, by["chronology"], [d.old], d.corpus)
    return calls


def case_mark_search_steps(m, d, mp):
    calls, _ = fake_ask(mp, d, m.mark)
    no_scans(mp, m, d)
    k = m.mark
    k.find_copies(d.row8, d.spans8[:1], d.home8, d.secs, d.corpus, Pool, others=True)
    k.find_copies(d.row2, d.spans2, d.home2, d.secs, d.corpus, Pool, facts=["The first fact.", "The second fact."])
    k.find_copies(d.row2, d.spans2, d.home2, d.secs, d.corpus, Pool)
    k.absent("the default port number", {"search_terms": ["port", "default"]}, d.secs, Pool, "Does it say this")
    k.missing_pieces(d.row8, d.spans8[:2], d.home8, d.secs, d.corpus, Pool)
    return calls


def case_mark_no_answer_rows(m, d, mp):
    calls, _ = fake_ask(mp, d, m.mark)
    no_scans(mp, m, d)
    by = {r.name: r for r in m.recipes.RECIPES}
    row = {**d.row8, "quote": d.spans8[0]["text"], "absent_part": "FastAPI needs Django to run", "search_terms": ["django"]}
    m.mark.unanswerable_row(row, by["unanswerable"], d.home8, d.secs, d.corpus, Pool, {})
    m.mark.unanswerable_row(row, by["false-premise"], d.home8, d.secs, d.corpus, Pool, {})
    return calls


def case_mark_build_row(m, d, mp):
    """Whole rows of several recipes, every check in order."""
    calls, _ = fake_ask(mp, d, m.mark, no=("Can a reader answer it from passage B", "Does this passage alone answer the whole question"))
    no_scans(mp, m, d)
    log = []
    jev_for(mp, m, log)
    by = {r.name: r for r in m.recipes.RECIPES}
    one = d.home8[:1]
    two = d.home2
    base = {"skip": False, "style": "Perfect grammar", "length": "long", "search_terms": ["install"], "excluded": "", "trap_quote": "",
            "absent_part": "", "term": ""}
    jobs = [("how-to", {**base, **d.row8, "quote": "", "contexts": [s["text"] for s in one]}),
            ("partly-answerable", {**base, **d.row8, "absent_part": "the cost of uv", "contexts": [s["text"] for s in one]}),
            ("list", {**base, **d.row8, "contexts": [s["text"] for s in one]}),
            ("comparison", {**base, **d.row2, "contexts": [s["text"] for s in two], "link_quotes": [s["text"][:20] for s in two]}),
            ("chained", {**base, **d.row2, "contexts": [s["text"] for s in two], "link_quotes": [s["text"][:20] for s in two]})]
    out = []
    for name, row in jobs:
        out.append(m.mark.build_row(row, by[name], d.secs, d.corpus, Pool)[1])
    return {"calls": calls, "jev": log, "outcomes": out}


def case_compose_steps(m, d, mp):
    calls, ask = fake_ask(mp, d, m.mark)
    no_scans(mp, m, d)
    c, k = m.compose, m.mark
    sys_ = k.READER_STANDARD
    a = {"query": d.row8["query"], "answer": d.row8["answer"]}
    b = {"query": d.row2["query"], "answer": d.row2["answer"]}
    c.confirm_chain(a, b, "uv", ask, sys_, d.home8[0]["text"], d.home2[0]["text"])
    c.confirm_chain(a, b, "", ask, sys_, d.home8[0]["text"], d.home2[0]["text"])
    c.confirm(d.row8["query"], "uv installs FastAPI.", d.spans8[0], d.home8[0], d.corpus, k)
    c.prove_section(d.row2["query"], d.home2[0], d.corpus, k)
    c.prove_section(d.row2["query"], d.home2[1], d.corpus, k, known=["Fact one.", "Fact two."], check=False)
    c.one_task("Install FastAPI with its extras", [1, 2], [s["text"] for s in d.home2], ask, sys_)
    cands = [{"answer": "First answer.", "span": d.spans2[0], "doc": d.spans2[0]["doc"], "sec_start": d.home2[0]["start"]},
             {"answer": "Second answer.", "span": d.spans2[1], "doc": d.spans2[1]["doc"], "sec_start": d.home2[1]["start"]}]
    c.pick_pieces("How is it different?", cands, ask, sys_)
    q = {"query": d.row2["query"]}
    c.one_page_whole(q, d.row2["answer"], d.secs, d.corpus, Pool, k)
    pieces = [{"fact": "Fact one.", "span": d.spans2[0]}, {"fact": "Fact two.", "span": d.spans2[1]}]
    c.grow_key(q, pieces, d.home2, d.secs, d.corpus, Pool, k)
    c.fact_copies(q, pieces, d.secs, d.corpus, Pool, k)
    c.scoped(q, "Fact one.", d.spans7, k)
    long = next(s for s in d.secs if len(s["text"]) > 400 and s["text"].count(". ") > 3)
    mp.setattr(k, "reader_check", lambda question, answer, spans: (calls.append(["reader_check", question, answer,
                                                                                 [s["text"] for s in spans]]) or ("NOT GIVEN", "")))
    c.trim({"doc": long["doc"], "start": long["start"], "end": long["end"], "text": long["text"]}, "Fact one.", d.row2["query"], d.corpus, k)
    c.confirm(d.row8["query"], "uv installs FastAPI.", d.spans8[0], d.home8[0], d.corpus, k)    # refused: asked for a fuller quote
    return calls


def case_compose_read_once_and_rows(m, d, mp):
    calls, ask = fake_ask(mp, d, m.mark, no=("Can a reader answer it from passage B",))
    no_scans(mp, m, d)
    log = []
    jev_for(mp, m, log)
    c, k = m.compose, m.mark
    q = {"query": d.row2["query"]}
    pieces = [{"fact": "Fact one.", "span": d.spans2[0]}, {"fact": "Fact two.", "span": d.spans2[1]}]
    c.read_once(q, pieces, d.home2, d.secs, d.corpus, Pool, k)
    import numpy as np
    plans = [{"need": "How do I install it?"}, {"need": "How can I install it?"}]
    c.distinct(plans, np.ones((2, 2)) / np.sqrt(2), ask, k.READER_STANDARD)
    piece = lambda s, h: {"query": "q", "answer": "An answer.", "doc": s["doc"], "sec_start": h["start"], "span": s}
    chain = {"kind": "chain", "name": "uv", "description": "the installer", "length": "long", "persona": "New developer",
             "query": "How do I install FastAPI with the tool that manages my project?",
             "pieces": [piece(d.spans2[0], d.home2[0]), piece(d.spans2[1], d.home2[1])]}
    out = [c.check_composed(chain, d.secs, d.corpus, Pool, k)[1],
           c.check_composed({**chain, "kind": "spread", "query": d.row2["query"]}, d.secs, d.corpus, Pool, k)[1],
           c.check_composed({**chain, "kind": "comparison", "query": d.row2["query"]}, d.secs, d.corpus, Pool, k)[1]]
    return {"calls": calls, "jev": log, "outcomes": out}


def case_compose_length_rule(m, d, mp):
    return m.compose.length_rule()


def case_plan_prompts(m, d, mp):
    p, e = m.plan, m.examples
    secs = [{"doc": s["doc"], "trail": p.own_trail(d.corpus[s["doc"]], s["start"]), "summary": s["text"][:300].strip(),
             "themes": ["install", "settings"], "text": s["text"]} for s in d.others + d.home2]
    group = list(range(len(secs)))
    shown = e.pick("spread", random.Random(5), e.corpus_spread())
    calls, ask = fake_ask(mp, d)
    p.plan_groups([group, group[:3]], secs, ask)
    p.plan_groups([group], secs, ask, shape="comparison")
    return {"planner": p.PLANNER, "spread": p.planner_prompt(group, secs, "Tech lead", shown),
            "comparison": p.comparison_prompt(group[:4], secs, "Manager", n=3), "calls": calls}


def case_examples(m, d, mp):
    e = m.examples
    own = e.corpus_spread()
    return {"own": own, "spread": [e.pick("spread", random.Random(s), own) for s in range(6)],
            "spread_generic": [e.pick("spread", random.Random(s)) for s in range(3)],
            "chain": [e.pick("chain", random.Random(s)) for s in range(6)]}


def case_recipe_rules(m, d, mp):
    return [[r.name, r.rule] for r in m.recipes.RECIPES]


def case_final_check(m, d, mp):
    no_scans(mp, m, d)
    sent = []

    def parse(model, response_format, messages):
        sent.append([model, response_format.__name__, messages])
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(parsed=None))],
                               usage=SimpleNamespace(prompt_tokens=0, completion_tokens=0))
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(parse=parse)))
    r2 = d.rows["fa-002"]
    m.final_check.check({**r2, "persona": "Tech lead"}, d.secs, d.corpus, m.mark, client)
    m.final_check.check({k: v for k, v in r2.items() if k != "kind"}, d.secs, d.corpus, m.mark, client)
    return sent


def case_pool(m, d, mp):
    pl = m.pool
    r2 = d.rows["fa-002"]
    out = [list(pl.prompt(r2, d.home7[0], [1, 2], "a developer who reads code")),
           list(pl.prompt(d.rows["fa-008"], d.others[0], [1], "a general reader"))]
    calls, ask = fake_ask(mp, d)
    pl.stands_alone(ask, d.spans8[0], "a general reader")
    pl.judge_passage(ask, r2, d.home7[0], [1, 3], d.corpus[d.home7[0]["doc"]], "a developer who reads code")
    return {"prompts": out, "calls": calls}


def case_jev_scripts(m, d, mp):
    return {"bands": question(m.jev_bands.ASK), "scan": m.jev_scan.ASK, "sufficient": question(m.jev_sufficient.ASK)}


def case_jev_bands_sample(m, d, mp, tmp_path):
    jb = m.jev_bands
    sent = []

    def parse(**k):
        sent.append(k)
        return SimpleNamespace(usage=SimpleNamespace(input_tokens=0, output_tokens=0), parsed_output=None)
    mp.setattr(jb.anthropic, "Anthropic", lambda **k: SimpleNamespace(messages=SimpleNamespace(parse=parse)), raising=False)
    rows = jb.dev_rows()[:2]
    out = tmp_path / "scores.json"
    out.write_text(json.dumps({r["id"]: [0.95 if i < 3 else 0.0 for i in range(len(d.secs))] for r in rows}), encoding="utf-8")
    mp.setattr(jb, "OUT", out)
    mp.setattr(m.mark, "load_corpus", lambda: (d.corpus, d.secs))
    jb.sample(SimpleNamespace(size=2))
    return [{k: (v.__name__ if k == "output_format" else v) for k, v in s.items()} for s in sent]


# The RAGAS writing prompts: the whole text RAGAS sends, built by RAGAS itself (writer environment only).

def case_generate_prompts(m, d, mp):
    pytest.importorskip("ragas")
    g = importlib.import_module("evaluation.writer.generate")
    from ragas.prompt.pydantic_prompt import StringIO
    from ragas.testset.persona import Persona
    from ragas.testset.synthesizers.multi_hop.prompts import QueryConditions
    from ragas.testset.synthesizers.single_hop.prompts import QueryCondition
    persona = Persona(name="New developer", role_description="Understands programming and APIs in general.")
    text = d.home8[0]["text"]
    out = {"fixed": [g.SAME_SUBJECT, g.CHAIN, g.COMPARE, g.SupportsPrompt.instruction, g.NotesPrompt.instruction],
           "notes": g.NotesPrompt().to_string(StringIO(text=text)), "supports": g.SupportsPrompt().to_string(StringIO(text=text))}
    by = {r.name: r for r in m.recipes.RECIPES}
    for name in ("how-to", "yes/no", "exact term", "list", "false-premise", "partly-answerable", "unanswerable", "scattered"):
        p = g.copy_for(by[name], object()).generate_query_reference_prompt
        out[name] = p.to_string(QueryCondition(persona=persona, term="uv", context=text, query_length="medium",
                                               query_style="Perfect grammar"))
    for name in ("comparison", "chained", "broad", "abstract", "planned-spread"):
        p = g.copy_for(by[name], object()).generate_query_reference_prompt
        out[name] = p.to_string(QueryConditions(persona=persona, themes=["uv"], context=[text, d.home2[0]["text"]],
                                                query_length="long", query_style="Perfect grammar"))
    for name in ("planned-chain", "planned-spread"):
        out["plan " + name] = g.plan_prompt(by[name]).to_string(g.PlanInput(
            persona="New developer: role", need="How do I install it?", gives=["a", "b"], link="", context=[text],
            query_length="short", query_style="Perfect grammar"))
    ask, find = g.blind_prompt()
    out["blind ask"] = ask.to_string(g.BlindInput(persona="Manager: role", headings=["A > B", "C"], query_length="short",
                                                  query_style="Web search like queries"))
    out["blind find"] = find.to_string(g.FindInput(question="How do I install it?", passages=[text, d.home2[0]["text"]]))
    return out


def case_compose_writer(m, d, mp):
    pytest.importorskip("ragas")
    c, e = m.compose, m.examples
    link = {"persona": "New developer", "words": "the installer",
            "pieces": [{"query": d.row8["query"], "answer": "uv", "span": d.spans8[0]},
                       {"query": d.row2["query"], "answer": "It differs.", "span": d.spans2[0]}]}
    who, length, text = c.compose_inputs(link, random.Random(3))
    shown = e.pick("chain", random.Random(4))
    p = c.compose_prompt(shown)
    return {"inputs": [who, length, text], "prompt": p.to_string(c.ComposeInput(persona=who, material=text, query_length=length))}


CASES = {name[5:]: f for name, f in sorted(globals().items()) if name.startswith("case_")}


def captured():
    return json.loads(FIXTURE.read_text(encoding="utf-8")) if FIXTURE.exists() else {}


@pytest.mark.parametrize("name", list(CASES))
def test_every_prompt_is_what_the_old_code_sent(name, m, d, monkeypatch, tmp_path):
    f = CASES[name]
    got = f(m, d, monkeypatch, tmp_path) if "tmp_path" in f.__code__.co_varnames[:f.__code__.co_argcount] else f(m, d, monkeypatch)
    got = json.loads(json.dumps(got, ensure_ascii=False))             # the fixture's form: tuples as lists
    if WRITE:
        saved = captured()
        saved[name] = got
        FIXTURE.parent.mkdir(exist_ok=True)
        FIXTURE.write_text(json.dumps(saved, indent=1, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
        return
    want = captured().get(name)
    assert want is not None, f"no captured prompts for {name}"
    assert got == want


# ---------- the files themselves ----------

def writer_files():
    """The question writer's prompt files: everything in prompts/ except the answer step's and the judge's."""
    from evaluation.writer import prompts
    return sorted(p for p in prompts.FOLDER.iterdir() if not p.name.startswith(("answer_", "judge_")))


def test_every_prompt_file_was_sent_by_some_case_above(m):
    """Each file is covered by the comparison: none is left unchecked (the RAGAS ones only where RAGAS is installed)."""
    from evaluation.writer import prompts
    if WRITE:
        pytest.skip("capturing")
    ragas = importlib.util.find_spec("ragas") is not None
    needs_ragas = lambda name: name.startswith(("generate_", "compose_chain_"))
    want = {p.name for p in writer_files() if ragas or not needs_ragas(p.name)}
    assert want - set(prompts.loaded()) == set()


def test_prompt_files_have_lf_line_endings_and_end_with_one_newline():
    for p in writer_files():
        raw = p.read_bytes()
        assert b"\r" not in raw and raw.endswith(b"\n"), p.name


def test_a_slot_is_filled_once_and_other_braces_stay(tmp_path, monkeypatch):
    from evaluation.writer import prompts
    monkeypatch.setattr(prompts, "_texts", {})
    path = tmp_path / "x_v1.txt"
    path.write_bytes(b'Say {what} as {"json": 1} for {who}.\n')
    assert prompts.fill(path, what="{who}", who="Ann") == 'Say {who} as {"json": 1} for Ann.'   # str.format would fail here
    with pytest.raises(KeyError):
        prompts.fill(path, what="x")                                                           # a slot left empty
    with pytest.raises(KeyError):
        prompts.fill(path, what="x", who="y", extra="z")                                       # a value with no slot


def test_a_file_with_windows_line_endings_is_refused(tmp_path, monkeypatch):
    from evaluation.writer import prompts
    monkeypatch.setattr(prompts, "_texts", {})
    path = tmp_path / "y_v1.txt"
    path.write_bytes(b"Line one.\r\nLine two.\r\n")
    with pytest.raises(ValueError):
        prompts.text(path)
