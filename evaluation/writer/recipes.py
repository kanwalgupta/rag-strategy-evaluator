# One recipe per question kind and trap (docs/QUESTION_PLAN.md). A recipe is written by its own RAGAS copy; the fields
# say which sections it may use and what the row must look like. Rules follow GRADING_RULES sections 7 and 8.
from dataclasses import dataclass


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


RECIPES = [
    Recipe("how-to", "how-to", "Ask how to do something concrete, starting from the person's situation.", "how_to"),
    Recipe("yes/no", "yes/no", "Ask a yes/no question. The passage must settle it. Prefer a question whose answer is no.", "rule"),
    Recipe("why", "why", "Ask why. The passage must state the reason in words, not leave it to be inferred.", "reason"),
    Recipe("fact", "fact", "Ask What or Which for one specific fact, name or value stated in the passage. Not how to do something, and not a yes/no.", "fact"),
    Recipe("exact term", "exact term", "The person knows what a thing does but not what it is called, and asks for its exact name, describing it in ordinary words. The given term is the answer: it must not appear in the question.", "fact"),
    Recipe("list", "list", "Ask for all the items of the list. Do not say how many there are. Quote each item, separated by ' || '; a lead-in sentence goes with the first item.", "list"),
    Recipe("comparison", "comparison", "Ask how the two passages' subjects differ. Neither passage alone may answer it. Quote from both, separated by ' || '. link_quotes holds one quote from each passage showing what they share; if they share no real subject, skip.", pair=True),
    Recipe("chained", "chained", "The answer must need both passages: one step's result is needed for the next. Do not name the link between them. If the second passage already shows or repeats what the first gives, so that it answers the whole question alone, skip. Quote from both, separated by ' || '. link_quotes holds one quote from each passage showing what they share; if they share no real subject, skip.", pair=True),
    Recipe("broad", "list", "Ask one broad question whose answer needs all the passages, such as the different ways to do something. Each passage must add a part. Quote from every passage, separated by ' || '. link_quotes holds one quote from each passage showing what they share; if they share no real subject, skip.", pair=True, link="subject"),
    Recipe("scattered", "list", "Ask the broad question a newcomer asks about the feature or idea this passage covers, such as what types of it there are, what it is used for, or what it gives them, whose full answer is likely spread over several pages. Do not narrow it to this passage. One question only. Not so broad that it covers the whole tool, such as all the steps to build an app. Do not say how many parts the answer has. Quote each part this passage gives, separated by ' || '.", "list", link="gather"),
    Recipe("paraphrase", "how-to", "Word the question as someone who never saw the passage would. Avoid the passage's own words and code names.", "how_to", tags=("paraphrase",)),
    Recipe("false-premise", "why", "Write a question that wrongly assumes the opposite of something the passage clearly states, without flagging it. Use whichever form fits: why, how, what or yes/no. answer corrects the assumption using only the passage's words. quote is the passage text that contradicts it. absent_part is the wrong assumption, as one plain statement.", "rule", tags=("false-premise",), outcome="false-premise"),
    Recipe("exclusion-list", "fact", "Ask about the list while ruling out one item that would otherwise be a right answer: 'apart from X, which...'. It must sound like something a person would really ask; if not, skip. Quote only the remaining items, separated by ' || '. excluded is the thing ruled out, in the question's words. trap_quote is the passage text about it.", "list", tags=("exclusion",)),
    Recipe("exclusion-elsewhere", "fact", "Ask about a topic both passages answer, ruling out the first passage's answer, which would otherwise be right. The answer must be in the second passage. It must sound like something a person would really ask; if the two passages have no natural link, skip. Quote only from the second passage. excluded is the thing ruled out, in the question's words. trap_quote is the first passage's text about it.", pair=True, tags=("exclusion",)),
    Recipe("exclusion-claim", "yes/no", "Ask a yes/no question that makes a claim about something the passage rules out ('does X do A but not B?'). Quote the words that settle it. excluded is the thing ruled out, in the question's words. trap_quote is the text about it.", "rule", tags=("exclusion",)),
    Recipe("chronology", "yes/no", "Only if the passage states that an old way was replaced or deprecated by a new one: ask a yes/no question about whether the old way is still right. Otherwise skip. A plain do this, then that is not enough. trap_quote is the text stating the change.", "change", tags=("chronology",)),
    Recipe("chronology-across", "yes/no", "Only if a conclusion follows from the two passages together, and neither states it: ask a yes/no question about that conclusion. Otherwise skip. Quote from both, separated by ' || '. trap_quote is the sentence of the first passage that the conclusion depends on. link_quotes holds one quote from each passage showing what they share.", pair=True, tags=("chronology",)),
    Recipe("partly-answerable", "how-to", "Ask a two-part question. The passage answers the first part. The second part is natural and on the same topic, but no document of this kind would likely answer it, such as a limit, a default, a cost or a comparison with an outside tool. answer covers the first part and says the second is not covered. quote answers the first part. absent_part is the second part. search_terms are several single words a document answering it would use. In answer, say 'the documents' for the missing part.", "how_to", tags=("partly-answerable",), outcome="partly"),
    Recipe("unanswerable", "how-to", "Ask something specific a real person would ask on this topic that the passage does not answer, though it sounds like it might. Use whichever form fits: how, what, which or yes/no. answer says the documents do not cover it. quote is the nearby text that sounds right but does not answer. absent_part is the whole question. search_terms are several single words a document answering it would use. Pick something this passage's neighbours are unlikely to cover: a limit, an internal detail, or a comparison with an outside tool.", outcome="unanswerable"),
    Recipe("conflicting", "fact", "Only if the two passages state different things about the same fact: ask about that fact, and quote each version, separated by ' || '. Old and new versions are not a conflict. Otherwise skip.", pair=True, tags=("conflicting",)),
    # Test of three ways to write chained and spread-out questions (DECISIONS 2026-11-04); none is in the target mix yet.
    Recipe("planned-chain", "chained", "Ask what the plan's need describes, as this person would. One question only: never two needs joined with 'and'. The answer must need every passage: a result of one passage is needed to use the next. Do not name the link between them. If the passages do not support the plan, skip. Quote from every passage, separated by ' || '. link_quotes holds one quote from each passage showing what they share.", pair=True, link="plan"),
    Recipe("planned-spread", "list", "Ask what the plan's need describes, as this person would: one need whose answer is spread over the passages, each adding its own part. One question only: never two needs joined with 'and'. Do not say how many parts there are. If the passages do not support the plan, skip. Quote from every passage, separated by ' || '. link_quotes holds one quote from each passage showing what they share.", pair=True, link="plan"),
    Recipe("abstract", "list", "Ask one broad question, built on the themes given, whose answer needs all the passages. One question only: never two needs joined with 'and'. Each passage must add a part. Quote from every passage, separated by ' || '. link_quotes holds one quote from each passage showing what they share; if they share no real subject, skip.", pair=True, link="abstract"),
    # The composer's pool (DECISIONS 2026-11-05): one-page questions whose answer names something another page may ask about.
    Recipe("pool", "fact", "Ask one question this person would ask whose answer is a specific named thing the passage states: a person, place, organisation, event, policy, form, product, option or term. The answer is short and names it. Quote the words that state it.", link="pool"),
    Recipe("blind", "list", "Asked from the person and the headings only; the passages that answer it are found afterwards.", pair=True, link="blind"),
]
TEST_LINKS = {"plan", "abstract", "blind"}            # written outside the normal build, by generate.py write-plans and write --only abstract
OUTSIDE_BUILD = TEST_LINKS | {"pool"}                  # never written by a normal build; the pool is written with write --only pool

# How many finished questions of each recipe: the proportions of the 107 checked questions, at least 5 of each kind and trap so
# it can be compared (a setting).
MIX = {"how-to": 10, "yes/no": 8, "why": 8, "fact": 6, "exact term": 6, "list": 3, "comparison": 5, "chained": 5, "broad": 4, "scattered": 8,
       "paraphrase": 7, "false-premise": 7, "exclusion-list": 3, "exclusion-elsewhere": 3, "exclusion-claim": 3, "chronology": 4,
       "chronology-across": 1, "partly-answerable": 7, "unanswerable": 6, "conflicting": 1,
       "planned-chain": 0, "planned-spread": 0, "abstract": 0, "blind": 0, "pool": 0}
