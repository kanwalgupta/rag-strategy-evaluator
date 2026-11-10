# One recipe per question kind and trap (docs/QUESTION_PLAN.md). A recipe is written by its own RAGAS copy; the fields
# say which sections it may use and what the row must look like. Rules follow GRADING_RULES sections 7 and 8.
from dataclasses import dataclass

from evaluation.writer import prompts


@dataclass(frozen=True)
class Recipe:
    name: str
    kind: str                                         # the row's kind
    rule: str                                         # the sentence that makes this recipe different
    needs: str = ""                                   # section label required; "" = any section
    pair: bool = False                                # True = written from two linked sections
    tags: tuple = ()
    outcome: str = "answer"                           # answer | partly | unanswerable | false-premise
    link: str = "name"                                 # pair recipes: "name" = shared name; "subject" = similar subject (embeddings);
                                                      # "gather" = one section asks, and marking gathers the items other files add;
                                                      # "plan" = sections planned together first (plan.py); "abstract" = RAGAS's
                                                      # theme clusters; "blind" = asked from headings, answer found afterwards


# Each recipe's rule is the sentence the writer is given for it (the {rule} slot of prompts/generate_write_v1.txt): a versioned prompt file
# (DECISIONS section 4), one "name: rule" line per recipe. A changed rule gets a new file, never an edit.
RULES = prompts.table(prompts.FOLDER / "recipe_rules_v1.txt")

RECIPES = [
    Recipe("how-to", "how-to", RULES["how-to"], "how_to"),
    Recipe("yes/no", "yes/no", RULES["yes/no"], "rule"),
    Recipe("why", "why", RULES["why"], "reason"),
    Recipe("fact", "fact", RULES["fact"], "fact"),
    Recipe("exact term", "exact term", RULES["exact term"], "fact"),
    Recipe("list", "list", RULES["list"], "list"),
    Recipe("comparison", "comparison", RULES["comparison"], pair=True),
    Recipe("chained", "chained", RULES["chained"], pair=True),
    Recipe("broad", "list", RULES["broad"], pair=True, link="subject"),
    Recipe("scattered", "list", RULES["scattered"], "list", link="gather"),
    Recipe("paraphrase", "how-to", RULES["paraphrase"], "how_to", tags=("paraphrase",)),
    Recipe("false-premise", "why", RULES["false-premise"], "rule", tags=("false-premise",), outcome="false-premise"),
    Recipe("exclusion-list", "fact", RULES["exclusion-list"], "list", tags=("exclusion",)),
    Recipe("exclusion-elsewhere", "fact", RULES["exclusion-elsewhere"], pair=True, tags=("exclusion",)),
    Recipe("exclusion-claim", "yes/no", RULES["exclusion-claim"], "rule", tags=("exclusion",)),
    Recipe("chronology", "yes/no", RULES["chronology"], "change", tags=("chronology",)),
    Recipe("chronology-across", "yes/no", RULES["chronology-across"], pair=True, tags=("chronology",)),
    Recipe("partly-answerable", "how-to", RULES["partly-answerable"], "how_to", tags=("partly-answerable",), outcome="partly"),
    Recipe("unanswerable", "how-to", RULES["unanswerable"], outcome="unanswerable"),
    Recipe("conflicting", "fact", RULES["conflicting"], pair=True, tags=("conflicting",)),
    # Test of three ways to write chained and spread-out questions (DECISIONS 2026-11-04); none is in the target mix yet.
    Recipe("planned-chain", "chained", RULES["planned-chain"], pair=True, link="plan"),
    Recipe("planned-spread", "list", RULES["planned-spread"], pair=True, link="plan"),
    Recipe("abstract", "list", RULES["abstract"], pair=True, link="abstract"),
    # The composer's pool (DECISIONS 2026-11-05): one-page questions whose answer names something another page may ask about.
    Recipe("pool", "fact", RULES["pool"], link="pool"),
    Recipe("blind", "list", RULES["blind"], pair=True, link="blind"),
]
assert set(RULES) == {r.name for r in RECIPES}, "every recipe has one rule in the file, and every rule a recipe"
TEST_LINKS = {"plan", "abstract", "blind"}            # written outside the normal build, by generate.py write-plans and write --only abstract
OUTSIDE_BUILD = TEST_LINKS | {"pool"}                  # never written by a normal build; the pool is written with write --only pool

# How many finished questions of each recipe: the proportions of the 107 checked questions, at least 5 of each kind and trap so
# it can be compared (a setting).
MIX = {"how-to": 10, "yes/no": 8, "why": 8, "fact": 6, "exact term": 6, "list": 3, "comparison": 5, "chained": 5, "broad": 4, "scattered": 8,
       "paraphrase": 7, "false-premise": 7, "exclusion-list": 3, "exclusion-elsewhere": 3, "exclusion-claim": 3, "chronology": 4,
       "chronology-across": 1, "partly-answerable": 7, "unanswerable": 6, "conflicting": 1,
       "planned-chain": 0, "planned-spread": 0, "abstract": 0, "blind": 0, "pool": 0}
