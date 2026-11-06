# Read and write stages of the question writer, built on RAGAS 0.4.3 (DECISIONS 2026-10-31; docs/QUESTION_PLAN.md).
# Needs the writer environment (requirements-writer.txt), not the project's .venv.
#   python -m evaluation.writer.generate read                 read every section once, save the graph
#   python -m evaluation.writer.generate write --per-recipe 6 write questions, one RAGAS copy per recipe
import argparse
import asyncio
import functools
import json
import os
import random
import re
import typing as t
from collections import Counter
from dataclasses import dataclass

from openai import AsyncOpenAI, BadRequestError
from pydantic import BaseModel
from ragas import SingleTurnSample
from ragas.llms import llm_factory
from ragas.llms.base import InstructorBaseRagasLLM
from ragas.prompt import PydanticPrompt
from ragas.prompt.pydantic_prompt import StringIO
from ragas.run_config import RunConfig
from ragas.testset.graph import KnowledgeGraph, Node, NodeType, Relationship
from ragas.testset.persona import Persona
from ragas.testset.synthesizers.base import QueryLength, QueryStyle
from ragas.testset.synthesizers.generate import TestsetGenerator
from ragas.testset.synthesizers.multi_hop.abstract import MultiHopAbstractQuerySynthesizer
from ragas.testset.synthesizers.multi_hop.base import MultiHopScenario
from ragas.testset.synthesizers.multi_hop.prompts import QueryConditions
from ragas.testset.synthesizers.multi_hop.specific import MultiHopSpecificQuerySynthesizer
from ragas.testset.synthesizers.single_hop.prompts import QueryCondition
from ragas.testset.synthesizers.single_hop.specific import SingleHopScenario, SingleHopSpecificQuerySynthesizer
from ragas.testset.transforms import apply_transforms
from ragas.testset.transforms.base import LLMBasedExtractor
from ragas.testset.transforms.engine import Parallel
from ragas.testset.transforms.extractors.llm_based import NERExtractor, ThemesExtractor

from evaluation.parse import READABLE, parse
from evaluation.writer import trace
from evaluation.writer.plan import own_trail, spread_examples
from evaluation.writer.recipes import MIX, OUTSIDE_BUILD, RECIPES, TEST_LINKS
from evaluation.writer.settings import (DOCS, DRAFTS_BY_RECIPE, DRAFTS_PER_QUESTION, LENGTHS, MIN_DRAFTS, PERSONAS, QUESTIONS, ROOT,
                                        SEARCH_SHARE, WORK, persona_weights)
from evaluation.writer.spans import CHANGE, in_prose, sections

READER, WRITER = "gpt-6-luna", "gpt-6.1-sol"
SEED = 42
HUB_SHARE = 0.03                                      # a name in more than 3% of sections links too much to mean anything
MAX_STYLE = 6
LINK_TOP = 10                                         # each section's closest sections in other files, by summary
LINK_MIN = 0.3                                        # JEV score a shortlisted pair needs to be linked
PAIR_MIN = 0.5                                        # JEV score a pair needs to be written as a chain or comparison first
SCREENED = {"chained": "chain", "comparison": "compare"}
RARE_SECTIONS = 5                                     # an exact-term name appears in at most this many sections
SEARCH_RECIPES = {"how-to", "fact", "paraphrase"}     # a search box suits these; other kinds depend on their wording
ALL_PERSONAS = {name: Persona(name=name, role_description=role) for group in PERSONAS.values() for name, role in group.items()}


def pick_persona(rng):
    """A persona shapes how a question is asked, by the mix in settings.py."""
    weights = persona_weights()
    return ALL_PERSONAS[rng.choices(list(weights), list(weights.values()))[0]]


def pick_length(rng, recipe):
    """Drawn by the shares in settings.py. A two-part question doesn't fit the shortest length."""
    two_part = recipe.pair or recipe.outcome == "partly"
    names = [n for n in LENGTHS if not (two_part and n == "short")]
    return QueryLength(rng.choices(names, [LENGTHS[n][0] for n in names])[0])


def pick_style(rng, recipe, length):
    if length == QueryLength.SHORT and recipe.name in SEARCH_RECIPES and rng.random() < SEARCH_SHARE:
        return QueryStyle.WEB_SEARCH_LIKE
    return QueryStyle.PERFECT_GRAMMAR


def load_env():
    for line in open(ROOT / ".env", encoding="utf-8"):
        if "=" in line:
            k, v = line.strip().split("=", 1)
            os.environ.setdefault(k, v)


usage = {}


def client_for(model):
    """An OpenAI client that counts tokens, and translates settings RAGAS doesn't know are gone from these newer models."""
    client = AsyncOpenAI()
    orig = client.chat.completions.create

    async def create(*a, **k):
        if "max_tokens" in k:
            k["max_completion_tokens"] = k.pop("max_tokens")
        k.pop("temperature", None)
        k.pop("top_p", None)
        r = await orig(*a, **k)
        if getattr(r, "usage", None):
            s = usage.setdefault(model, {"calls": 0, "in": 0, "out": 0})
            s["calls"] += 1
            s["in"] += r.usage.prompt_tokens
            s["out"] += r.usage.completion_tokens
        return r
    client.chat.completions.create = create
    return client


class Supports(BaseModel):
    how_to: bool = False
    reason: bool = False
    rule: bool = False
    fact: bool = False
    order: bool = False
    about: str = ""


class SupportsPrompt(PydanticPrompt[StringIO, Supports]):
    instruction = ("Read this passage from a set of documents and say what it clearly states.\n"
                   "how_to: concrete steps, a setting or code for doing something.\n"
                   "reason: a reason given in words (why something is so). Not merely implied.\n"
                   "rule: a clear rule or statement that could be wrongly reversed, including what is not allowed or not needed.\n"
                   "fact: a specific fact, name, value or definition.\n"
                   "order: an order of steps or events, or that something old was replaced or deprecated.\n"
                   "about: the subject in 3 to 6 plain words.")
    input_model = StringIO
    output_model = Supports


@dataclass
class SupportsExtractor(LLMBasedExtractor):
    property_name: str = "supports"
    prompt: PydanticPrompt = None

    async def extract(self, node):
        result = await self.prompt.generate(self.llm, data=StringIO(text=node.get_property("page_content")))
        return self.property_name, result.model_dump()


class Notes(BaseModel):
    summary: str
    themes: list[str]
    names: list[str]
    how_to: bool = False
    reason: bool = False
    rule: bool = False
    fact: bool = False
    order: bool = False
    about: str = ""


class NotesPrompt(PydanticPrompt[StringIO, Notes]):
    instruction = ("Read this section from a set of documents and take notes. The notes are used later to choose sections for test "
                   "questions of every kind and to link sections on the same subject. Use only what the section states.\n"
                   "summary: at most 6 sentences: what it explains, the steps it gives, the reasons it gives, its rules (including what "
                   "is not allowed or not needed), its specific facts, names and values, and anything it says changed or was replaced.\n"
                   "themes: at most 10 short phrases for its subjects.\n"
                   "names: at most 10 exact names it mentions, such as code names, options, tools and standards, written as in the text.\n"
                   "how_to: concrete steps, a setting or code for doing something.\n"
                   "reason: a reason given in words (why something is so). Not merely implied.\n"
                   "rule: a clear rule or statement that could be wrongly reversed, including what is not allowed or not needed.\n"
                   "fact: a specific fact, name, value or definition.\n"
                   "order: an order of steps or events, or that something old was replaced or deprecated.\n"
                   "about: the subject in 3 to 6 plain words.")
    input_model = StringIO
    output_model = Notes


@dataclass
class NotesExtractor(LLMBasedExtractor):
    """One reading call per section (DECISIONS 2026-11-03), in place of RAGAS's separate names and themes calls and our own
    'supports' call. The summary only chooses and links sections: answers come from quotes found in the files."""
    property_name: str = "notes"
    prompt: PydanticPrompt = None

    async def extract(self, node):
        result = await self.prompt.generate(self.llm, data=StringIO(text=node.get_property("page_content")))
        return self.property_name, result.model_dump()


def spread_notes(node):
    """The one reply, filed under the names the rest of the pipeline reads."""
    n = node.get_property("notes") or {}
    node.add_property("summary", n.get("summary", ""))
    node.add_property("themes", n.get("themes", []))
    node.add_property("entities", n.get("names", []))
    node.add_property("supports", {k: n.get(k) for k in ("how_to", "reason", "rule", "fact", "order", "about")})


def corpus_sections():
    out = []
    for path in sorted(p for p in DOCS.iterdir() if p.suffix.lower() in READABLE):
        text = open(path, encoding="utf-8", newline="").read()
        elements = parse(path.name, text)
        for name, a, b in sections(path.name, text, elements):
            lists = any(e["type"] == "list" and a <= e["start"] < b for e in elements)
            out.append({"doc": name, "start": a, "end": b, "text": text[a:b], "has_list": lists})
    return out


def link_shared_names(kg):
    """Link sections sharing a rare name. Exact names in a table, never embeddings or a tested search; a name in too many
    sections (status_code is in 23 files) links everything to everything, so it is left out."""
    where = {}
    for node in kg.nodes:
        for e in {str(x).strip().lower() for x in node.get_property("entities") or []}:
            if len(e) > 2:
                where.setdefault(e, []).append(node)
    limit = max(2, int(HUB_SHARE * len(kg.nodes)))
    pairs = {}
    for name, nodes in where.items():
        if 2 <= len(nodes) <= limit:
            for i, a in enumerate(nodes):
                for b in nodes[i + 1:]:
                    pairs.setdefault((a.id, b.id), (a, b, []))[2].append(name)
    for a, b, names in pairs.values():
        kg.relationships.append(Relationship(source=a, target=b, type="entities_overlap",
                                             properties={"entities_overlap_score": 1.0, "overlapped_items": names}))
    return len(pairs)


def jev_many(jobs):
    """JEV scores for many (state, questions) jobs at once, retried on errors. A job that keeps failing scores 0 here: these
    scores only order or filter candidates, and a lost link is safer than an invented one."""
    from typesafe_sdk import AsyncTypeSafeClient
    spent = {"calls": 0, "in": 0}

    async def run():
        gate = asyncio.Semaphore(32)

        async def one(c, state, questions):
            async with gate:
                for attempt in range(3):
                    try:
                        r = await c.system_one(state=state, questions=questions)
                        spent["calls"] += 1
                        spent["in"] += (r.usage.input_tokens or 0) if r.usage else 0
                        return {k: v.noul for k, v in r.answers.items()}
                    except Exception:
                        await asyncio.sleep(2 * (attempt + 1))
                return {k: 0.0 for k in questions}
        async with AsyncTypeSafeClient() as c:
            return await asyncio.gather(*[one(c, s, q) for s, q in jobs])
    out = asyncio.run(run())
    print(f"JEV {spent['calls']} calls, ${spent['in'] * 0.042 / 1e6:.2f}")
    for (state, questions), scores in zip(jobs, out):              # what was scored and the score, without the long texts
        trace.record("JEV score", state={k: str(v)[:200] for k, v in state.items()}, scores=scores)
    return out


SAME_SUBJECT = "Are these two sections about the same subject, so that one question from a newcomer could need both?"


def cmd_link(args):
    """Link sections on the same subject though they share no name (DECISIONS 2026-11-03). The embedding model reads each
    section's summary and shortlists its closest sections in other files; JEV keeps the pairs it judges to share a subject.
    Tested on the sections Kanwal's several-piece questions need: 30% of those pairs found, against 11% by the earlier links;
    JEV at 0.3 removed 1,084 links and none of those pairs. The embedding model is outside the comparison."""
    from sentence_transformers import SentenceTransformer
    from typesafe_sdk import Noul
    kg = KnowledgeGraph.load(WORK / "graph.json")
    kg.relationships = [r for r in kg.relationships if r.type != "subject_similar"]
    texts = [n.get_property("summary") or "" for n in kg.nodes]
    if not all(texts):
        raise SystemExit("every section needs a summary: run the read step first")
    v = SentenceTransformer("sentence-transformers/all-mpnet-base-v2").encode(texts, normalize_embeddings=True)
    sims = v @ v.T
    pairs = set()
    for i, a in enumerate(kg.nodes):
        others = [j for j in sims[i].argsort()[::-1] if doc_of(kg.nodes[j]) != doc_of(a)][:LINK_TOP]
        pairs |= {tuple(sorted((i, int(j)))) for j in others}
    pairs = sorted(pairs)
    scores = jev_many([({"section A": texts[a], "section B": texts[b]}, {"same": Noul(instructions=SAME_SUBJECT)}) for a, b in pairs])
    count = 0
    for (a, b), s in zip(pairs, scores):
        if s["same"] >= LINK_MIN:
            node = kg.nodes[a]
            kg.relationships.append(Relationship(source=node, target=kg.nodes[b], type="subject_similar",
                                                 properties={"overlapped_items": [(node.get_property("supports") or {}).get("about", "")]}))
            count += 1
    kg.save(WORK / "graph.json")
    print(f"subject links {count} of {len(pairs)} shortlisted")


CHAIN = ("Does passage B use a specific result, value or output that passage A produces, so that a real task needs A's "
         "step first and then B's?")
COMPARE = "Do both passages describe different options for the same job, so that someone choosing could ask how they differ?"


def linked_pairs(kg):
    """Every pair of sections from different files linked by a shared name or a similar subject."""
    out = {}
    for r in kg.relationships:
        if r.type in ("entities_overlap", "subject_similar") and doc_of(r.source) != doc_of(r.target):
            out.setdefault(tuple(sorted((str(r.source.id), str(r.target.id)))), r)
    return out


def cmd_screen(args):
    """JEV reads every linked pair: is it a chain? a comparison? It writes nothing and decides nothing alone: it only orders
    what the writer tries first. Saved to screen.json."""
    from typesafe_sdk import Noul
    kg = KnowledgeGraph.load(WORK / "graph.json")
    nodes = {str(n.id): n for n in kg.nodes}
    pairs = list(linked_pairs(kg))
    text = lambda i: nodes[i].get_property("page_content")
    p = jev_many([({"passage A": text(a), "passage B": text(b)}, {"chain": Noul(instructions=CHAIN), "compare": Noul(instructions=COMPARE)})
                  for a, b in pairs])
    out = {"pairs": [{"ids": list(ab), **s} for ab, s in zip(pairs, p)]}
    (WORK / "screen.json").write_text(json.dumps(out), encoding="utf-8")
    print(len(pairs), "pairs:", sum(x["chain"] >= PAIR_MIN for x in out["pairs"]), "chains,",
          sum(x["compare"] >= PAIR_MIN for x in out["pairs"]), "comparisons")


def cmd_read(args):
    secs = corpus_sections()
    if args.limit:
        secs = secs[:args.limit]
    print(f"{len(secs)} sections")
    nodes = [Node(type=NodeType.CHUNK, properties={"page_content": s["text"], "document_metadata":
             {"doc": s["doc"], "start": s["start"], "end": s["end"], "has_list": s["has_list"]}}) for s in secs]
    kg = KnowledgeGraph(nodes=nodes)
    llm = WriterLLM(READER)                               # the same connector as the writer: replies may hold code
    apply_transforms(kg, [NotesExtractor(llm=llm, prompt=NotesPrompt())], run_config=RunConfig(max_workers=32, timeout=120, max_retries=3))
    missing = 0
    for node in kg.nodes:
        missing += not node.get_property("notes")
        spread_notes(node)
    print("sections without notes", missing)
    print("links", link_shared_names(kg))
    kg.save(WORK / args.out)
    print(Counter(k for n in kg.nodes for k, v in (n.get_property("supports") or {}).items() if v is True))
    print(json.dumps(usage))


class Written(BaseModel):
    skip: bool
    query: str
    answer: str
    quote: str
    absent_part: str
    search_terms: list[str]
    excluded: str
    trap_quote: str
    link_quotes: list[str]


COMMON = """Write one test question and its answer from the passage or passages.
- You are the persona given. You know what that person knows about their field, and you do not know what these documents say.
- Your background shapes how you ask, never what the answer is. The answer comes only from the text.
- {rule}
- Use only what the text states. Add nothing from your own knowledge.
- Ask about how things work, not about example values or sample data in the text.
- The question must make sense alone: never say "this passage", "the docs" or "the above".
- Ask what this person really needs for their work. Never turn a sentence of the text around into a question.
- query_length sets how long the question is: {lengths}. Count the words. Short questions leave out background and detail.
- query_style is the form: "Perfect grammar" is a full sentence; "Web search like queries" is a few keywords typed into a search box.
- If the text cannot support a good question of this kind, set skip to true and leave the rest empty.
- query is the question. answer is its answer. quote is exact words copied from the text, character for character.
- In answer, never write "the text" or "the passage": answer directly, or say "the documents". Leave fields you don't need empty.
Real questions, for their plain tone only. Take no topic or wording from them:
{style}"""


def style_examples(recipe):
    """Real questions to imitate: dev rows only, so the holdout stays unseen. Kanwal's first; LLM rows he approved where
    he wrote none of this type. The test recipes for several pages see real questions whose answers needed several pages."""
    if recipe.link in TEST_LINKS:
        return "\n".join(f"- {q}" for q in spread_examples(MAX_STYLE))
    rows = [json.loads(line) for line in open(QUESTIONS, encoding="utf-8")]
    rows = [r for r in rows if r["split"] == "dev"]
    tag = recipe.tags[0] if recipe.tags else None
    mine = [r for r in rows if (tag in (r.get("tags") or []) if tag else (r.get("kind") == recipe.kind and not r.get("tags")))]
    if recipe.outcome == "unanswerable":
        mine = [r for r in rows if r["type"] == "unanswerable" and not r.get("tags")]
    mine.sort(key=lambda r: (r["source"] != "hand-written", r["id"]))
    hand = [r for r in rows if r["source"] == "hand-written"]
    picked = mine[:MAX_STYLE] or hand[:MAX_STYLE]
    return "\n".join(f"- {r['question']}" for r in picked)


class SingleWrite(PydanticPrompt[QueryCondition, Written]):
    input_model = QueryCondition
    output_model = Written


class PairWrite(PydanticPrompt[QueryConditions, Written]):
    input_model = QueryConditions
    output_model = Written


def fits(node, recipe):
    """Which sections a recipe may use. The labels come from the read stage; "has_list" from the parser."""
    meta = node.get_property("document_metadata") or {}
    if recipe.needs == "list":
        return bool(meta.get("has_list"))
    if recipe.needs == "change":                      # a narrowing only: the writer still decides, and may skip
        return bool(CHANGE.search(node.get_property("page_content")))
    return not recipe.needs or (node.get_property("supports") or {}).get(recipe.needs) is True


def spread(items, doc_of, rng):
    """Shuffle with a seed, then one per file before a second one from any file, so no file dominates."""
    rng.shuffle(items)
    seen, first, later = set(), [], []
    for it in items:
        d = doc_of(it)
        (later if d in seen else first).append(it)
        seen.add(d)
    return first + later


def doc_of(node):
    return (node.get_property("document_metadata") or {}).get("doc")


def counted_failure(sample):
    """One failed question is a counted failure; RAGAS would otherwise stop the whole run on it."""
    @functools.wraps(sample)
    async def run(self, scenario, callbacks):
        try:
            return await sample(self, scenario, callbacks)
        except Exception as e:
            return SingleTurnSample(user_input="FAILED", rubrics={"failed": f"{type(e).__name__}: {str(e)[:160]}"})
    return run


@dataclass
class SingleCopy(SingleHopSpecificQuerySynthesizer):
    recipe: t.Any = None
    seed: int = SEED

    def get_node_clusters(self, knowledge_graph):
        nodes = [n for n in knowledge_graph.nodes if fits(n, self.recipe)]
        return spread(nodes, doc_of, random.Random(f"{self.seed}{self.recipe.name}"))

    async def _generate_scenarios(self, n, knowledge_graph, persona_list, callbacks):
        out = []
        rng = random.Random(f"{self.seed}{self.recipe.name}terms")
        texts = [n.get_property("page_content") for n in knowledge_graph.nodes]
        for node in self.get_node_clusters(knowledge_graph):
            terms = [str(x) for x in (node.get_property("entities") or []) if str(x).strip()]
            if self.recipe.name == "exact term":
                terms = [x for x in terms if " " not in x.strip() and ("_" in x or "." in x or x != x.lower())
                         and sum(x.lower() in s.lower() for s in texts) <= RARE_SECTIONS
                         and in_prose(x, node.get_property("page_content"))]      # not a name from example code (review: qw-012)
            if not terms:
                continue
            length = pick_length(rng, self.recipe)
            out.append(SingleHopScenario(term=rng.choice(terms), nodes=[node], persona=pick_persona(rng),
                                         style=pick_style(rng, self.recipe, length), length=length))
            if len(out) >= n:
                break
        return out

    @counted_failure
    async def _generate_sample(self, scenario, callbacks):
        ctx = scenario.nodes[0].get_property("page_content")
        r = await self.generate_query_reference_prompt.generate(
            data=QueryCondition(persona=scenario.persona, term=scenario.term, context=ctx, query_length=scenario.length.value,
                                query_style=scenario.style.value), llm=self.llm, callbacks=callbacks)
        return SingleTurnSample(user_input=r.query or "SKIP", reference=r.answer, reference_contexts=[ctx], rubrics={
            "written": r.model_dump_json(), "term": scenario.term, "persona": scenario.persona.name,
            "length": scenario.length.value, "style": scenario.style.value})


@dataclass
class PairCopy(MultiHopSpecificQuerySynthesizer):
    recipe: t.Any = None
    seed: int = SEED

    def get_node_clusters(self, knowledge_graph):
        """(sections, shared items) to write from. Chains and comparisons go best-screened first (cmd_screen); the rest, and
        anything below the screen's bar, follow in a seeded, file-spread order."""
        rng = random.Random(f"{self.seed}{self.recipe.name}")
        screen = json.loads((WORK / "screen.json").read_text(encoding="utf-8")) if (WORK / "screen.json").exists() else None
        wanted = "subject_similar" if self.recipe.link == "subject" else self.relation_type
        pairs = [([r.source, r.target], r.properties["overlapped_items"]) for r in knowledge_graph.relationships
                 if r.type == wanted and doc_of(r.source) != doc_of(r.target)]
        pairs = spread(pairs, lambda p: doc_of(p[0][0]), rng)
        key = SCREENED.get(self.recipe.name)
        if key and screen:
            score = {tuple(sorted(x["ids"])): x[key] for x in screen["pairs"]}
            best = lambda p: score.get(tuple(sorted((str(p[0][0].id), str(p[0][1].id)))), 0)
            pairs = sorted((p for p in pairs if best(p) >= PAIR_MIN), key=lambda p: -best(p)) + [p for p in pairs if best(p) < PAIR_MIN]
        return pairs

    async def _generate_scenarios(self, n, knowledge_graph, persona_list, callbacks):
        out = []
        rng = random.Random(f"{self.seed}{self.recipe.name}terms")
        for group, items in self.get_node_clusters(knowledge_graph):
            out.append(MultiHopScenario(combinations=[rng.choice(items)], nodes=group, persona=pick_persona(rng),
                                        style=QueryStyle.PERFECT_GRAMMAR, length=pick_length(rng, self.recipe)))
            if len(out) >= n:
                break
        return out

    @counted_failure
    async def _generate_sample(self, scenario, callbacks):
        ctx = self.make_contexts(scenario)
        r = await self.generate_query_reference_prompt.generate(
            data=QueryConditions(persona=scenario.persona, themes=scenario.combinations, context=ctx,
                                 query_length=scenario.length.value, query_style=scenario.style.value),
            llm=self.llm, callbacks=callbacks)
        return SingleTurnSample(user_input=r.query or "SKIP", reference=r.answer, reference_contexts=ctx, rubrics={
            "written": r.model_dump_json(), "persona": scenario.persona.name, "length": scenario.length.value,
            "style": scenario.style.value})


@dataclass
class AbstractCopy(MultiHopAbstractQuerySynthesizer):
    """RAGAS's own way to several pages, as the baseline of the test (DECISIONS 2026-11-04): clusters of sections joined by
    similar subjects, a theme combination chosen by RAGAS's prompts, then our writing prompt so the row has quotes to mark.
    Length and form are set as for every other recipe, so only the way of choosing sections differs."""
    recipe: t.Any = None
    seed: int = SEED

    def get_node_clusters(self, knowledge_graph, n=1):
        return knowledge_graph.find_n_indirect_clusters(n, relationship_condition=lambda r: r.type == "subject_similar", depth_limit=3)

    async def _generate_scenarios(self, n, knowledge_graph, persona_list, callbacks):
        rng = random.Random(f"{self.seed}{self.recipe.name}")
        out = await super()._generate_scenarios(n, knowledge_graph, persona_list, callbacks)
        for s in out:
            s.length = pick_length(rng, self.recipe)
            s.style = QueryStyle.PERFECT_GRAMMAR
        return out

    _generate_sample = PairCopy._generate_sample


class WriterLLM(InstructorBaseRagasLLM):
    """A connector for RAGAS's own LLM interface, so every writing call stays inside RAGAS's prompt path. RAGAS's default
    connector goes through a helper library that takes a code block inside an answer for the reply itself, and answers
    about code contain code blocks. This one asks OpenAI for a structured reply directly."""
    is_async = True

    def __init__(self, model):
        self.model = model
        self.client = AsyncOpenAI()

    def generate(self, prompt, response_model):
        raise NotImplementedError("the writer is async")

    async def agenerate(self, prompt, response_model):
        messages = [{"role": "user", "content": prompt}]
        try:
            r = await self.client.chat.completions.parse(model=self.model, response_format=response_model, messages=messages)
            parsed = None
        except BadRequestError as e:                      # a RAGAS reply with a free-form mapping can't be a strict schema
            if "Invalid schema" not in str(e):
                raise
            r = await self.client.chat.completions.create(model=self.model, response_format={"type": "json_object"}, messages=messages)
            parsed = response_model.model_validate_json(r.choices[0].message.content)
        s = usage.setdefault(self.model, {"calls": 0, "in": 0, "out": 0})
        s["calls"] += 1
        s["in"] += r.usage.prompt_tokens
        s["out"] += r.usage.completion_tokens
        out = parsed or r.choices[0].message.parsed
        trace.record("model", model=self.model, prompt=prompt, reply=trace.reply_of(out))
        return out


def copy_for(recipe, llm):
    prompt = PairWrite() if recipe.pair else SingleWrite()     # a fresh prompt each: RAGAS's default object is shared
    lengths = ", ".join(f"{name} is at most {words} words" for name, (_, words) in LENGTHS.items())
    prompt.instruction = COMMON.format(rule=recipe.rule, style=style_examples(recipe), lengths=lengths)
    prompt.examples = []
    cls = AbstractCopy if recipe.link == "abstract" else PairCopy if recipe.pair else SingleCopy
    return cls(name=recipe.name, llm=llm, recipe=recipe, generate_query_reference_prompt=prompt)


def cmd_write(args):
    kg = KnowledgeGraph.load(WORK / "graph.json")
    llm = WriterLLM(WRITER)
    wanted = (lambda r: r.name in args.only.split(",")) if args.only else (lambda r: MIX[r.name] and r.link not in OUTSIDE_BUILD)
    recipes = [r for r in RECIPES if wanted(r)]
    rows = []
    for recipe in recipes:                                # one run per recipe: RAGAS rounds shares, we want exact counts
        gen = TestsetGenerator(llm=llm, embedding_model=object(), knowledge_graph=kg, persona_list=list(ALL_PERSONAS.values()))
        ts = gen.generate(testset_size=args.per_recipe or max(MIN_DRAFTS, DRAFTS_BY_RECIPE.get(recipe.name, DRAFTS_PER_QUESTION) * MIX[recipe.name]), query_distribution=[(copy_for(recipe, llm), 1.0)],
                          run_config=RunConfig(max_workers=24, timeout=180, max_retries=3), raise_exceptions=False)
        for s in ts.samples:
            e = s.eval_sample
            if "written" not in (e.rubrics or {}):
                rows.append({"recipe": recipe.name, "failed": True, "why": (e.rubrics or {}).get("failed", "")})
                continue
            rows.append({"recipe": recipe.name, "term": e.rubrics.get("term", ""), "persona": e.rubrics.get("persona", ""),
                         "length": e.rubrics.get("length", ""), "style": e.rubrics.get("style", ""), **json.loads(e.rubrics["written"]),
                         "contexts": [c.split("\n\n", 1)[1] if c.startswith("<") else c for c in e.reference_contexts]})
        print(recipe.name, Counter("failed" if r.get("failed") else "skip" if r.get("skip") else "written"
                                   for r in rows if r["recipe"] == recipe.name))
    save_rows(WORK / args.out, rows, {r.name for r in recipes}, args.add)
    print(json.dumps(usage))


def save_rows(path, rows, done, add):
    """Write the rows; with add, rows of other recipes already in the file are kept."""
    if add and path.exists():
        rows = [r for r in map(json.loads, open(path, encoding="utf-8")) if r["recipe"] not in done] + rows
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


class PlanInput(BaseModel):
    persona: str
    need: str
    gives: list[str]
    link: str
    context: list[str]
    query_length: str
    query_style: str


class PlanWrite(PydanticPrompt[PlanInput, Written]):
    input_model = PlanInput
    output_model = Written


class BlindInput(BaseModel):
    persona: str
    headings: list[str]
    query_length: str
    query_style: str


class BlindQuestion(BaseModel):
    query: str


class BlindAsk(PydanticPrompt[BlindInput, BlindQuestion]):
    instruction = """You are the persona given, working with a tool, and you see only the headings of some of its documentation pages, never their text.
- Write one question you would really ask while doing your work, about one need that these pages probably answer between them.
- One question only: never two needs joined with 'and'.
- You know what this person knows about their field, and you do not know what these pages say. Assume nothing about the answer.
- Use your own words. Take no more words from the headings than a person who skimmed them would.
- The question must make sense alone: never say "these pages" or "the docs".
- query_length sets how long the question is: {lengths}. Count the words.
- query_style is the form: "Perfect grammar" is a full sentence; "Web search like queries" is a few keywords typed into a search box.
Real questions whose answers needed several pages, for their plain tone only. Take no topic or wording from them:
{style}"""
    input_model = BlindInput
    output_model = BlindQuestion


class FindInput(BaseModel):
    question: str
    passages: list[str]


class FoundPart(BaseModel):
    passage: int
    quote: str


class Found(BaseModel):
    answered: bool
    answer: str
    parts: list[FoundPart]


class BlindFind(PydanticPrompt[FindInput, Found]):
    instruction = """Find the answer to the question in the numbered passages, numbered from 1 in the order given.
- Use only what the passages state. Add nothing from your own knowledge.
- answered is true only if the passages together answer the whole question.
- parts: for every passage that gives a needed part of the answer, its number and the exact words, copied character for character.
  Leave out passages that only repeat a part another passage already gives.
- answer is the answer, as a direct reply to the person. Never write "the passage"."""
    input_model = FindInput
    output_model = Found


def plan_prompt(recipe):
    prompt = PlanWrite()
    lengths = ", ".join(f"{name} is at most {words} words" for name, (_, words) in LENGTHS.items())
    prompt.instruction = (COMMON.format(rule=recipe.rule, style=style_examples(recipe), lengths=lengths)
                          + "\nThe plan (need, gives, link) was made from summaries of the passages: write from the passages themselves.")
    prompt.examples = []
    return prompt


def blind_prompt():
    prompt = BlindAsk()
    lengths = ", ".join(f"{name} is at most {words} words" for name, (_, words) in LENGTHS.items())
    prompt.instruction = BlindAsk.instruction.format(lengths=lengths, style=style_examples(next(r for r in RECIPES if r.name == "blind")))
    prompt.examples = []
    find = BlindFind()
    find.examples = []
    return prompt, find


def blind_row(query, found, passages, base):
    """The found parts become the row; passages giving nothing are dropped. Returns (row, outcome)."""
    if not found or not found.answered or not found.parts:
        return {**base, "query": query, "skip": True}, "not answered by these sections"
    used = sorted({p.passage for p in found.parts if 1 <= p.passage <= len(passages)})
    if len(used) < 2:
        return {**base, "query": query, "skip": True}, "answered from one section"
    quotes = [next(p.quote for p in found.parts if p.passage == k) for k in used]
    return {**base, "skip": False, "query": query, "answer": found.answer, "quote": " || ".join(p.quote for p in found.parts),
            "absent_part": "", "search_terms": [], "excluded": "", "trap_quote": "", "link_quotes": quotes,
            "contexts": [passages[k - 1] for k in used]}, "written"


def cmd_write_plans(args):
    """Planned rows from plans.jsonl and blind rows from groups.json, both written by the writer model (DECISIONS 2026-11-04)."""
    kg = KnowledgeGraph.load(WORK / "graph.json")
    text = {str(n.id): n.get_property("page_content") for n in kg.nodes}
    trail = {str(n.id): heading_from(n.get_property("document_metadata")) for n in kg.nodes}
    llm = WriterLLM(WRITER)
    by_name = {r.name: r for r in RECIPES}
    plans = [json.loads(line) for line in open(WORK / "plans.jsonl", encoding="utf-8")] if args.plans else []
    groups = json.loads((WORK / "groups.json").read_text(encoding="utf-8"))["groups"][:args.blind]
    rng = random.Random(f"{SEED}write-plans")
    rows, outcomes = asyncio.run(write_plans_and_blind(llm, by_name, plans, groups, text, trail, rng))
    save_rows(WORK / args.out, rows, {"planned-chain", "planned-spread", "blind"} if plans else {"blind"}, args.add)
    print(Counter(outcomes))
    print(json.dumps(usage))


@functools.lru_cache(maxsize=None)
def doc_text(doc):
    return (DOCS / doc).read_text(encoding="utf-8")


def heading_from(meta):
    """What a blind question sees of a section: its headings, never its text."""
    return own_trail(doc_text(meta["doc"]), meta["start"])


async def write_plans_and_blind(llm, by_name, plans, groups, text, trail, rng):
    gate = asyncio.Semaphore(16)
    prompts = {name: plan_prompt(by_name[name]) for name in ("planned-chain", "planned-spread")}
    ask, find = blind_prompt()

    async def planned(p):
        recipe = by_name["planned-chain" if p["shape"] == "chain" else "planned-spread"]
        length = pick_length(rng, recipe)
        base = {"recipe": recipe.name, "persona": p["persona"], "length": length.value, "style": QueryStyle.PERFECT_GRAMMAR.value}
        async with gate:
            try:
                r = await prompts[recipe.name].generate(llm=llm, data=PlanInput(
                    persona=f"{p['persona']}: {ALL_PERSONAS[p['persona']].role_description}", need=p["need"], gives=p["gives"],
                    link=p["link"], context=p["contexts"], query_length=length.value, query_style=base["style"]))
            except Exception as e:
                return {**base, "failed": True, "why": f"{type(e).__name__}: {str(e)[:160]}"}, "failed"
        return {**base, **r.model_dump(), "contexts": p["contexts"]}, "skip" if r.skip else "written"

    async def blind(ids):
        recipe = by_name["blind"]
        persona = pick_persona(rng)
        length = pick_length(rng, recipe)
        style = pick_style(rng, by_name["how-to"], length)
        base = {"recipe": "blind", "persona": persona.name, "length": length.value, "style": style.value}
        async with gate:
            try:
                q = await ask.generate(llm=llm, data=BlindInput(persona=f"{persona.name}: {persona.role_description}",
                                                                headings=[trail[i] for i in ids], query_length=length.value, query_style=style.value))
                f = await find.generate(llm=llm, data=FindInput(question=q.query, passages=[text[i] for i in ids]))
            except Exception as e:
                return {**base, "failed": True, "why": f"{type(e).__name__}: {str(e)[:160]}"}, "failed"
        return blind_row(q.query, f, [text[i] for i in ids], base)

    done = await asyncio.gather(*[planned(p) for p in plans], *[blind(g) for g in groups])
    return [r for r, _ in done], [f"{r['recipe']}: {o}" for r, o in done]


def main():
    load_env()
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("read")
    r.add_argument("--limit", type=int, default=0)
    r.add_argument("--out", default="graph.json")
    w = sub.add_parser("write")
    w.add_argument("--per-recipe", type=int, default=0, help="0 writes four times the target mix")
    w.add_argument("--only", default="")
    w.add_argument("--add", action="store_true", help="replace only the written recipes, keep the others")
    w.add_argument("--out", default="written.jsonl")
    p = sub.add_parser("write-plans", help="planned rows from plans.jsonl and blind rows from groups.json (plan.py)")
    p.add_argument("--plans", action="store_true", help="write every plan in plans.jsonl")
    p.add_argument("--blind", type=int, default=0, help="blind questions, one from each of the first N groups")
    p.add_argument("--add", action="store_true")
    p.add_argument("--out", default="written_test.jsonl")
    sub.add_parser("screen")
    sub.add_parser("link")
    a = ap.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    print("trace:", trace.start(WORK, f"generate-{a.cmd}"))
    {"read": cmd_read, "write": cmd_write, "write-plans": cmd_write_plans, "link": cmd_link, "screen": cmd_screen}[a.cmd](a)


if __name__ == "__main__":
    main()
