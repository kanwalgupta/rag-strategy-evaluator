# What changes per document set (DECISIONS 2026-11-01). Later these come from asking the user: who mainly uses these documents, who
# else, and who only now and then. Nothing outside this file names the subject of the documents.
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
CORPUS = os.environ.get("WRITER_CORPUS", "fastapi")   # which documents: evaluation/<CORPUS>/docs (DECISIONS 2026-11-05)
DOCS = ROOT / "evaluation" / CORPUS / "docs"
WORK = ROOT / "evaluation" / CORPUS / "generated"     # the writer's working files, never pushed

MAINLY, ALSO, NOW_AND_THEN = 0.6, 0.3, 0.1           # how the three answers become a mix: a rough guide, not a measurement
PROFILES = {
    "fastapi": {
        "audience": "a developer who reads code",    # the careful reader's background: for HR policies, an employee
        "reader": "a developer",                      # the same person, in a short phrase
        "examples": "questions.jsonl",                # real questions, shown for tone only (dev rows)
        "personas": {
            MAINLY: {"New developer": "Understands programming and APIs in general, is new to this tool, and has practical questions while building.",
                     "Experienced developer": "Understands programming and APIs well, is new to this tool, and has questions about edge cases and limits."},
            ALSO: {"Tech lead": "Understands software design, is new to this tool, and has questions about how parts fit and what to choose."},
            NOW_AND_THEN: {"Manager": "Understands software projects without writing code, and has questions about what the tool offers.",
                           "Technical writer": "Understands documentation, and has questions about what exists and how it is described."},
        }},
    "squad": {                                        # encyclopedia articles: the second corpus every writer method is tested on
        "audience": "a general reader",
        "reader": "a general reader",
        "examples": "questions_handwritten.jsonl",
        "personas": {
            MAINLY: {"Student": "Studies the subject in general, is new to this topic, and has questions while reading up on it.",
                     "Curious reader": "Reads widely, knows little about this topic, and wants specific facts and reasons."},
            ALSO: {"Teacher": "Knows the wider field, is preparing a lesson on this topic, and has questions about what happened and why."},
            NOW_AND_THEN: {"Journalist": "Writes for a general audience, and has questions about who, when and what changed.",
                           "Researcher": "Knows research methods, and has questions about causes, links and evidence."},
        }},
}
PROFILE = PROFILES[CORPUS]
AUDIENCE, READER, PERSONAS = PROFILE["audience"], PROFILE["reader"], PROFILE["personas"]
QUESTIONS = ROOT / "evaluation" / CORPUS / PROFILE["examples"]

DRAFTS_PER_QUESTION, MIN_DRAFTS = 4, 10               # drafts written per finished question wanted: chosen, not measured yet
DRAFTS_BY_RECIPE = {"chained": 12, "scattered": 8}    # measured in samples (2026-11-03): about 1 in 10 chained and 1 in 8 scattered drafts pass
LENGTHS = {"short": (0.4, 8), "medium": (0.4, 15), "long": (0.2, 30)}   # share of questions, most words: averages about 12, as Kanwal's do
SEARCH_SHARE = 0.5                                    # of short how-to, fact and paraphrase questions, typed like a search
MAX_PARAPHRASE = 0.6                                  # a paraphrase may share at most this share of its words with the marked text


def persona_weights():
    """Each group's share, split evenly between the people in it."""
    return {name: share / len(group) for share, group in PERSONAS.items() for name in group}
