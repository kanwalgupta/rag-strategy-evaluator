# Read and write stages of the question writer, built on RAGAS 0.4.3 (DECISIONS 2026-10-31; docs/QUESTION_PLAN.md).
# Needs the writer environment (requirements-writer.txt), not the project's .venv.
#   python -m evaluation.writer.generate read                 read every section once, save the graph
#   python -m evaluation.writer.generate write --per-recipe 6 write questions, one RAGAS copy per recipe
import argparse
import functools
import json
import os
import random
import re
import typing as t
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from openai import AsyncOpenAI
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
from ragas.testset.synthesizers.multi_hop.base import MultiHopScenario
from ragas.testset.synthesizers.multi_hop.prompts import QueryConditions
from ragas.testset.synthesizers.multi_hop.specific import MultiHopSpecificQuerySynthesizer
from ragas.testset.synthesizers.single_hop.prompts import QueryCondition
from ragas.testset.synthesizers.single_hop.specific import SingleHopScenario, SingleHopSpecificQuerySynthesizer
from ragas.testset.transforms import apply_transforms
from ragas.testset.transforms.base import LLMBasedExtractor
from ragas.testset.transforms.engine import Parallel
from ragas.testset.transforms.extractors.llm_based import NERExtractor, ThemesExtractor

from evaluation.parse import parse
from evaluation.writer.recipes import MIX, RECIPES
from evaluation.writer.settings import DRAFTS_PER_QUESTION, LENGTHS, MIN_DRAFTS, PERSONAS, SEARCH_SHARE, persona_weights
from evaluation.writer.spans import sections

ROOT = Path(__file__).resolve().parent.parent.parent
DOCS = ROOT / "evaluation" / "fastapi" / "docs"
QUESTIONS = ROOT / "evaluation" / "fastapi" / "questions.jsonl"
WORK = ROOT / "evaluation" / "fastapi" / "generated"
READER, WRITER = "gpt-6-luna", "gpt-6.1-sol"
SEED = 42
HUB_SHARE = 0.03                                      # a name in more than 3% of sections links too much to mean anything
MAX_STYLE = 6
CHANGE = re.compile(r"(?i)\b(deprecated|replaced|no longer|previously|used to|was changed|older versions?)\b")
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


def corpus_sections():
    out = []
    for path in sorted(DOCS.glob("*.md")):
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


def cmd_link(args):
    """Multi-hop abstract: link sections on a similar subject though they share no name. The embedding model reads the
    reader's short notes on each section, and is outside the comparison (DECISIONS 2026-10-31)."""
    from sentence_transformers import SentenceTransformer
    kg = KnowledgeGraph.load(WORK / "graph.json")
    kg.relationships = [r for r in kg.relationships if r.type != "subject_similar"]
    notes = [" ".join([(n.get_property("supports") or {}).get("about", "")] + [str(x) for x in n.get_property("themes") or []])
             for n in kg.nodes]
    v = SentenceTransformer("sentence-transformers/all-mpnet-base-v2").encode(notes, normalize_embeddings=True)
    sims = v @ v.T
    count = 0
    for i, a in enumerate(kg.nodes):
        others = [j for j in sims[i].argsort()[::-1] if doc_of(kg.nodes[j]) != doc_of(a) and j > i][:2]
        for j in others:
            if sims[i, j] >= args.similar:
                kg.relationships.append(Relationship(source=a, target=kg.nodes[j], type="subject_similar",
                                                     properties={"overlapped_items": [(a.get_property("supports") or {}).get("about", "")]}))
                count += 1
    kg.save(WORK / "graph.json")
    print("subject links", count)


def cmd_read(args):
    secs = corpus_sections()
    if args.limit:
        secs = secs[:args.limit]
    print(f"{len(secs)} sections")
    nodes = [Node(type=NodeType.CHUNK, properties={"page_content": s["text"], "document_metadata":
             {"doc": s["doc"], "start": s["start"], "end": s["end"], "has_list": s["has_list"]}}) for s in secs]
    kg = KnowledgeGraph(nodes=nodes)
    llm = llm_factory(READER, client=client_for(READER))
    apply_transforms(kg, [Parallel(NERExtractor(llm=llm), ThemesExtractor(llm=llm),
                                   SupportsExtractor(llm=llm, prompt=SupportsPrompt()))],
                     run_config=RunConfig(max_workers=32, timeout=120, max_retries=3))
    print("links", link_shared_names(kg))
    kg.save(WORK / "graph.json")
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
    he wrote none of this type."""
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
                         and sum(x.lower() in s.lower() for s in texts) <= RARE_SECTIONS]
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
        wanted = "subject_similar" if self.recipe.link == "subject" else self.relation_type
        pairs = [(r.source, r, r.target) for r in knowledge_graph.relationships
                 if r.type == wanted and doc_of(r.source) != doc_of(r.target)]
        return spread(pairs, lambda p: doc_of(p[0]), random.Random(f"{self.seed}{self.recipe.name}"))

    async def _generate_scenarios(self, n, knowledge_graph, persona_list, callbacks):
        out = []
        rng = random.Random(f"{self.seed}{self.recipe.name}terms")
        for a, rel, b in self.get_node_clusters(knowledge_graph):
            out.append(MultiHopScenario(combinations=[rng.choice(rel.properties["overlapped_items"])], nodes=[a, b], persona=pick_persona(rng),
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
        r = await self.client.chat.completions.parse(model=self.model, response_format=response_model,
                                                     messages=[{"role": "user", "content": prompt}])
        s = usage.setdefault(self.model, {"calls": 0, "in": 0, "out": 0})
        s["calls"] += 1
        s["in"] += r.usage.prompt_tokens
        s["out"] += r.usage.completion_tokens
        return r.choices[0].message.parsed


def copy_for(recipe, llm):
    prompt = PairWrite() if recipe.pair else SingleWrite()     # a fresh prompt each: RAGAS's default object is shared
    lengths = ", ".join(f"{name} is at most {words} words" for name, (_, words) in LENGTHS.items())
    prompt.instruction = COMMON.format(rule=recipe.rule, style=style_examples(recipe), lengths=lengths)
    prompt.examples = []
    cls = PairCopy if recipe.pair else SingleCopy
    return cls(name=recipe.name, llm=llm, recipe=recipe, generate_query_reference_prompt=prompt)


def cmd_write(args):
    kg = KnowledgeGraph.load(WORK / "graph.json")
    llm = WriterLLM(WRITER)
    recipes = [r for r in RECIPES if not args.only or r.name in args.only.split(",")]
    rows = []
    for recipe in recipes:                                # one run per recipe: RAGAS rounds shares, we want exact counts
        gen = TestsetGenerator(llm=llm, embedding_model=object(), knowledge_graph=kg, persona_list=list(ALL_PERSONAS.values()))
        ts = gen.generate(testset_size=args.per_recipe or max(MIN_DRAFTS, DRAFTS_PER_QUESTION * MIX[recipe.name]), query_distribution=[(copy_for(recipe, llm), 1.0)],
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
    path = WORK / "written.jsonl"
    if args.add and path.exists():
        done = {r.name for r in recipes}
        rows = [r for r in map(json.loads, open(path, encoding="utf-8")) if r["recipe"] not in done] + rows
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(json.dumps(usage))


def main():
    load_env()
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("read")
    r.add_argument("--limit", type=int, default=0)
    w = sub.add_parser("write")
    w.add_argument("--per-recipe", type=int, default=0, help="0 writes four times the target mix")
    w.add_argument("--only", default="")
    w.add_argument("--add", action="store_true", help="replace only the written recipes, keep the others")
    k = sub.add_parser("link")
    k.add_argument("--similar", type=float, default=0.6)
    a = ap.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    {"read": cmd_read, "write": cmd_write, "link": cmd_link}[a.cmd](a)


if __name__ == "__main__":
    main()
