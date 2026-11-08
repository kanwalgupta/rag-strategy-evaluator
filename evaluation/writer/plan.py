# Plan-first path for chained and spread-out questions (Kanwal's design, DECISIONS 2026-11-04). One-file questions keep the
# cheaper path in generate.py. Here related sections are grouped first, a stronger model plans which combination a person
# would really ask about, and only then is the question written (generate.py write-plans), from the full sections.
#   python -m evaluation.writer.plan groups                   free: groups of related sections -> groups.json
#   python -m evaluation.writer.plan plan --groups 15 --budget 2   Sonnet reads each group's summaries -> plans.jsonl
import argparse
import json
import posixpath
import random
import re
from concurrent.futures import ThreadPoolExecutor

from pydantic import BaseModel

from evaluation.writer.settings import AUDIENCE, DOCS, PERSONAS, QUESTIONS, WORK, persona_weights
from evaluation.writer.spans import heading_trail

SEED = 42
GROUP_MAX = 12                                        # sections per group the planner reads: enough to combine, few enough to read well
PER_FILE = 4                                          # sections one file may give a group: one page filled 8 of 12 (groups, 2026-11-04)
MIN_NEIGHBOURS = 2                                    # a section with fewer related sections in other files starts no group
MIN_SECTIONS, MAX_SECTIONS = 2, 4                     # sections one question may need (Kanwal agreed, a setting)
NEED_WORDS = 20                                       # longest planned question; Kanwal's middleware question has 10 words
COMPARE_WORDS = 25                                    # a comparison names two things: 6 of 16 sample plans took 21-24 words (2026-11-07)
PLANS_PER_GROUP = 2                                   # sample of 3 plans: all joined two or three needs, none was a chain; the
                                                      # prompt now asks for one need and a chain where the group holds one
WEIGHT = {"page_link": 3, "subject_similar": 2, "entities_overlap": 1}   # an author's own link says most, a shared name least
MIN_LINK = 2                                          # a shared name alone pulled unrelated pages into a group (groups, 2026-11-04)
LINK = re.compile(r"\]\(([^)\s#]+\.md)(?:#([^)\s]*))?\)")
ROLES = {name: role for group in PERSONAS.values() for name, role in group.items()}


def slug(heading):
    """A heading as Markdown anchors spell it: lower case, punctuation dropped, spaces to hyphens."""
    return re.sub(r"\s+", "-", re.sub(r"[^\w\s-]", "", heading.strip().lower()))


def page_links(secs):
    """Links an author wrote from one page to another: [text](../tutorial/x.md#anchor). Files are stored flat, so
    tutorial/x.md is tutorial__x.md. A link to an anchor lands on that heading's section, else on the page's first section.
    Returns {(i, j)} as indexes into secs, between different files."""
    by_doc = {}
    for j, s in enumerate(secs):
        by_doc.setdefault(s["doc"], []).append(j)
    out = set()
    for i, s in enumerate(secs):
        here = posixpath.dirname(s["doc"].replace("__", "/"))
        for m in LINK.finditer(s["text"]):
            target = posixpath.normpath(posixpath.join(here, m.group(1))).replace("/", "__")
            if target not in by_doc or target == s["doc"]:
                continue
            anchor = m.group(2) or ""
            hit = next((j for j in by_doc[target] if anchor and slug(secs[j]["heading"]) == anchor), by_doc[target][0])
            out.add((i, hit))
    return out


def own_trail(text, start):
    """The headings above a section and its own heading, which is its first line."""
    line = text.find("\n", start)
    return heading_trail(text, len(text) if line < 0 else line)


def load_sections():
    """The graph's sections with what the read step noted, and its links (names, subjects) as index pairs."""
    g = json.loads((WORK / "graph.json").read_text(encoding="utf-8"))
    corpus = {}
    secs, index = [], {}
    for n in g["nodes"]:
        p, meta = n["properties"], n["properties"]["document_metadata"]
        if meta["doc"] not in corpus:
            corpus[meta["doc"]] = (DOCS / meta["doc"]).read_text(encoding="utf-8")
        trail = own_trail(corpus[meta["doc"]], meta["start"])
        index[n["id"]] = len(secs)
        secs.append({"id": n["id"], "doc": meta["doc"], "start": meta["start"], "text": p["page_content"], "summary": p.get("summary", ""),
                     "themes": p.get("themes", []), "trail": trail, "heading": trail.split(" > ")[-1] if trail else ""})
    links = [(index[r["source"]], index[r["target"]], r["type"]) for r in g["relationships"]
             if r["type"] in WEIGHT and r["source"] in index and r["target"] in index]
    return secs, links


def neighbours(secs, links):
    """Each section's related sections in other files, scored by how they are linked."""
    score = {}
    for i, j, kind in links + [(i, j, "page_link") for i, j in page_links(secs)]:
        if secs[i]["doc"] == secs[j]["doc"]:
            continue
        for a, b in ((i, j), (j, i)):
            score.setdefault(a, {}).setdefault(b, 0)
            score[a][b] += WEIGHT[kind]
    return {a: {b: v for b, v in d.items() if v >= MIN_LINK} for a, d in score.items()}


def make_groups(secs, score, count, seed=SEED):
    """A group is a starting section and its best-linked sections in other files. Starting sections are spread over files:
    one per file before a second from any file, in a seeded order, so no page dominates."""
    rng = random.Random(seed)
    starts = [i for i in range(len(secs)) if len(score.get(i, {})) >= MIN_NEIGHBOURS]
    rng.shuffle(starts)
    seen, first, later = set(), [], []
    for i in starts:
        (later if secs[i]["doc"] in seen else first).append(i)
        seen.add(secs[i]["doc"])
    groups = []
    for i in first + later:
        best, per_file = [], {secs[i]["doc"]: 1}
        for j in sorted(score[i], key=lambda j: (-score[i][j], j)):
            if per_file.get(secs[j]["doc"], 0) < PER_FILE and len(best) < GROUP_MAX - 1:
                best.append(j)
                per_file[secs[j]["doc"]] = per_file.get(secs[j]["doc"], 0) + 1
        groups.append([i] + best)
        if len(groups) >= count:
            break
    return groups


def spread_examples(limit=6):
    """Real questions whose answers needed pieces from several files: dev rows only, so the holdout stays unseen. Kanwal's
    first. Shown for their tone and shape, never their topic."""
    rows = [json.loads(line) for line in open(QUESTIONS, encoding="utf-8")]
    out = []
    for r in rows:
        pieces = {}
        for g in r.get("gold") or []:
            pieces.setdefault(g.get("piece", 0), set()).add(g["doc"])
        if r["split"] == "dev" and len(pieces) > 1 and not set.intersection(*pieces.values()):
            out.append(r)
    if not out:                                       # a set with no such questions yet: its hand-written dev questions, for tone
        out = [r for r in rows if r["split"] == "dev" and r["source"] == "hand-written"]
    out.sort(key=lambda r: (r["source"] != "hand-written", r["id"]))
    return [r["question"] for r in out[:limit]]


class Plan(BaseModel):
    shape: str                                        # chain | spread
    need: str
    sections: list[int]
    gives: list[str]
    link: str


class Plans(BaseModel):
    plans: list[Plan]


PLANNER = f"You plan test questions for a search system over a set of documents read by {AUDIENCE}. You use only what you are shown."


def planner_prompt(group, secs, persona, shown, n=PLANS_PER_GROUP):
    """Spread questions only: the planner writes the question itself (DECISIONS 2026-11-05). Chains come from proven one-page
    questions in compose.py. shown is the worked examples drawn for this call (examples.py)."""
    listed = "\n\n".join(f"[{k}] file: {secs[i]['doc']} | headings: {secs[i]['trail']}\nsummary: {secs[i]['summary']}\n"
                         f"themes: {', '.join(secs[i]['themes'])}" for k, i in enumerate(group, 1))
    return (f"Person: {persona}: {ROLES[persona]} You know what this person knows about their field, and you do not know what these "
            f"documents say.\n\nSections, each with the headings above it and a summary:\n\n{listed}\n\n"
            "Worked examples, from other documents. Learn the shape a real person's question takes; take no topic or wording from them.\n\n"
            f"{shown}\n\n"
            f"Plan up to {n} questions this person would really ask while doing their work, each one need whose full answer is spread over "
            f"{MIN_SECTIONS} to {MAX_SECTIONS} of these sections from at least two different files, such as the kinds, ways or options for one "
            "job, each section adding its own part. For each plan: shape, always spread; need, the question itself, exactly as this person "
            f"would type it: one thing only, at most {NEED_WORDS} words, asking about the one job or category in their own words, never "
            "listing the parts and never two asks joined with 'and'; sections, their numbers; gives, what each listed section adds, in the "
            "same order, in a few words; link, empty. Every section must add a part the answer needs: do not pad. Use only what the "
            "summaries state. If no combination is a question this person would really ask, return no plans.")


# Closed comparisons (DECISIONS 2026-11-07): one point asked about two named things, each stated in its own section, so the key
# is exactly two facts and cannot miss an item. The normal build's open 'how does X differ from Y?' rows were stitched or answered
# by one page (Gate 1 reviews), so the point must be the same for both things and a person must have a reason to ask about both.
COMPARE_RULE = ("Plan up to {n} comparison questions this person would really ask while doing their work. Each sets two named things of "
                "the same kind side by side on one specific point, such as whether both allow something, which of the two does something, "
                "or how the same setting differs between them. The two things are subjects the documents describe for their readers and "
                "that a person would choose between or look up side by side: options, features, rules or policies, products, places, "
                "people, organisations or events. Never compare two of the documents' own worked examples, sample data or sample values, "
                "which only illustrate something; nobody asks how two examples differ. The documents state the point for the first thing "
                "in one section and for the second thing in a section of a different file. When a section gives the point for several "
                "years, versions, places or conditions, the question names which one. Vary the form across your plans (which of the "
                "two, whether both, whether the same rule applies to each, what each requires); do not repeat one template. Ask about one point only, with a short answer that comes from both sections "
                "together; never an open 'how do they differ' or 'what are all the differences'. Do not plan it when one section already "
                "states the point for both things, or when the two things only share a name. For each plan: shape, always comparison; need, "
                "the question itself, exactly as this person would type it, at most {words} words; sections, exactly two section numbers, "
                "the first thing's then the second's; gives, what each states about the point, in a few words; link, the point compared. "
                "Use only what the summaries state. If no pair is a question this person would really ask, return no plans.")


def comparison_prompt(group, secs, persona, n=PLANS_PER_GROUP):
    """Comparison questions from one group's summaries: no worked examples yet, the rule carries the shape."""
    listed = "\n\n".join(f"[{k}] file: {secs[i]['doc']} | headings: {secs[i]['trail']}\nsummary: {secs[i]['summary']}\n"
                         f"themes: {', '.join(secs[i]['themes'])}" for k, i in enumerate(group, 1))
    return (f"Person: {persona}: {ROLES[persona]} You know what this person knows about their field, and you do not know what these "
            f"documents say.\n\nSections, each with the headings above it and a summary:\n\n{listed}\n\n"
            + COMPARE_RULE.format(n=n, words=COMPARE_WORDS))


def valid(plan, group, secs):
    """Plain Python: the numbers exist, are 2 to 4, come from at least two files, and each has what it gives. A spread question
    asks one thing within the word limit: the planner's first needs joined two asks in 12 of 22 (DECISIONS 2026-11-05)."""
    from evaluation.writer.examples import one_ask
    if plan.shape not in ("chain", "spread", "comparison") or not plan.need.strip():
        return False
    limit = COMPARE_WORDS if plan.shape == "comparison" else NEED_WORDS
    if plan.shape in ("spread", "comparison") and (not one_ask(plan.need) or len(plan.need.split()) > limit):
        return False
    if plan.shape == "comparison" and (len(plan.sections) != 2 or not plan.link.strip()):
        return False
    if not MIN_SECTIONS <= len(set(plan.sections)) == len(plan.sections) <= MAX_SECTIONS:
        return False
    if not all(1 <= k <= len(group) for k in plan.sections) or len(plan.gives) != len(plan.sections):
        return False
    if plan.shape == "chain" and not plan.link.strip():
        return False
    return len({secs[group[k - 1]]["doc"] for k in plan.sections}) >= 2


def pick_persona(rng):
    w = persona_weights()
    return rng.choices(list(w), list(w.values()))[0]


def plan_groups(groups, secs, ask, seed=SEED, pool=None, over=lambda: False, shape="spread"):
    """Sonnet plans from each group's summaries. Returns (plans, rejected count). The summary only chooses sections: the writer
    reads the full sections, and the marking proves every piece from the files. A group asked after the budget is spent is skipped.
    shape='comparison' plans closed comparisons instead of spread questions; a plan of the other shape is rejected."""
    from evaluation.writer import examples
    rng = random.Random(f"{seed}plan")
    own = examples.corpus_spread()
    personas = [pick_persona(rng) for _ in groups]
    shown = [examples.pick("spread", rng, own) for _ in groups]          # drawn in order: repeatable

    def one(k):
        if over():
            return k, []
        prompt = (comparison_prompt(groups[k], secs, personas[k]) if shape == "comparison"
                  else planner_prompt(groups[k], secs, personas[k], shown[k]))
        r = ask(PLANNER, prompt, Plans)
        if not r:
            return k, []
        return k, (r.plans if shape == "spread" else [p for p in r.plans if p.shape == shape])
    mapper = pool.map if pool else map
    out, rejected = [], 0
    for k, plans in mapper(one, range(len(groups))):
        for p in plans:
            if not valid(p, groups[k], secs):
                rejected += 1
                continue
            ids = [groups[k][n - 1] for n in p.sections]
            out.append({"group": k, "persona": personas[k], "shape": p.shape, "need": p.need, "link": p.link, "gives": p.gives,
                        "contexts": [secs[i]["text"] for i in ids], "docs": [secs[i]["doc"] for i in ids]})
    return out, rejected


def main():
    from evaluation.writer import mark
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("groups")
    g.add_argument("--count", type=int, default=15)
    p = sub.add_parser("plan")
    p.add_argument("--budget", type=float, required=True)
    p.add_argument("--shape", default="spread", choices=["spread", "comparison"])
    p.add_argument("--out", default="plans.jsonl")
    p.add_argument("--sample", type=int, default=0, help="plan only this many groups, drawn at random (seeded): a test sample")
    p.add_argument("--start", type=int, default=0, help="first group to plan, so a new run uses groups no earlier run used")
    p.add_argument("--count", type=int, default=0, help="number of groups to plan from --start (0: all)")
    a = ap.parse_args()
    secs, links = load_sections()
    if a.cmd == "groups":
        score = neighbours(secs, links)
        groups = make_groups(secs, score, a.count)
        found = page_links(secs)
        print(f"{len(secs)} sections; page links {len(found)}; sections able to start a group "
              f"{sum(len(v) >= MIN_NEIGHBOURS for v in score.values())}; groups {len(groups)}")
        (WORK / "groups.json").write_text(json.dumps({"groups": [[secs[i]["id"] for i in grp] for grp in groups]}), encoding="utf-8")
        for grp in groups[:3]:
            print("\n" + "\n".join(f"  {secs[i]['doc']} | {secs[i]['trail']}" for i in grp))
        return
    import anthropic
    from evaluation.writer.generate import load_env
    load_env()
    mark.client = anthropic.Anthropic(max_retries=8)
    from evaluation.writer import trace
    print("trace:", trace.start(WORK, "plan"))
    index = {s["id"]: i for i, s in enumerate(secs)}
    groups = [[index[x] for x in grp] for grp in json.loads((WORK / "groups.json").read_text(encoding="utf-8"))["groups"]]
    groups = groups[a.start:a.start + a.count if a.count else None]
    if a.sample:
        groups = random.Random(f"{SEED}sample").sample(groups, min(a.sample, len(groups)))
    with ThreadPoolExecutor(8) as pool:
        plans, rejected = plan_groups(groups, secs, mark.ask, pool=pool, over=lambda: mark.spent() >= a.budget, shape=a.shape)
    (WORK / a.out).write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in plans), encoding="utf-8")
    print(f"{len(plans)} plans ({sum(p['shape'] == 'chain' for p in plans)} chain), {rejected} rejected by the Python check; ${mark.spent():.2f}")


if __name__ == "__main__":
    main()
