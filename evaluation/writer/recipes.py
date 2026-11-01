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
    link: str = "name"                                 # pair recipes: "name" = shared name; "subject" = similar subject (embeddings)


RECIPES = [
    Recipe("how-to", "how-to", "Ask how to do something concrete, starting from the person's situation.", "how_to"),
    Recipe("yes/no", "yes/no", "Ask a yes/no question. The passage must settle it. Prefer a question whose answer is no.", "rule"),
    Recipe("why", "why", "Ask why. The passage must state the reason in words, not leave it to be inferred.", "reason"),
    Recipe("fact", "fact", "Ask for one specific fact stated in the passage.", "fact"),
    Recipe("exact term", "exact term", "The question must hinge on the exact code name given as the term.", "fact"),
    Recipe("list", "list", "Ask for all the items of the list. Do not say how many there are. Quote each item, separated by ' || '; a lead-in sentence goes with the first item.", "list"),
    Recipe("comparison", "comparison", "Ask how the two passages' subjects differ. Neither passage alone may answer it. Quote from both, separated by ' || '.", pair=True),
    Recipe("chained", "chained", "The answer must need both passages: one step's result is needed for the next. Do not name the link between them. Quote from both, separated by ' || '.", pair=True),
    Recipe("broad", "list", "Ask one broad question whose answer needs all the passages, such as the different ways to do something. Each passage must add a part. Quote from every passage, separated by ' || '.", pair=True, link="subject"),
    Recipe("paraphrase", "how-to", "Word the question as someone who never saw the passage would. Avoid the passage's own words and code names.", "how_to", tags=("paraphrase",)),
    Recipe("false-premise", "why", "Write a question that wrongly assumes the opposite of something the passage clearly states, without flagging it. answer corrects the assumption using only the passage's words. quote is the passage text that contradicts it.", "rule", tags=("false-premise",), outcome="false-premise"),
    Recipe("exclusion-list", "fact", "Ask about the list while ruling out one item: 'apart from X, which...'. It must sound like something a person would really ask; if not, skip. Quote only the remaining items, separated by ' || '.", "list", tags=("exclusion",)),
    Recipe("exclusion-elsewhere", "fact", "Ask about a topic both passages share, ruling out what the first passage says about it. The answer must be in the second passage. It must sound like something a person would really ask; if the two passages have no natural link, skip. Quote only from the second passage.", pair=True, tags=("exclusion",)),
    Recipe("exclusion-claim", "yes/no", "Ask a yes/no question that makes a claim about something the passage rules out ('does X do A but not B?'). Quote the words that settle it.", "rule", tags=("exclusion",)),
    Recipe("chronology", "yes/no", "Ask a yes/no question about what is the right way now, or what comes first. The passage must state the order, or that something old was replaced or deprecated.", "order", tags=("chronology",)),
    Recipe("partly-answerable", "how-to", "Ask a two-part question. The passage answers the first part. The second part is natural and on the same topic, but the passage does not answer it. answer covers the first part and says the second is not covered. quote answers the first part. absent_part is the second part. search_terms are several words a document answering it would use.", "how_to", tags=("partly-answerable",), outcome="partly"),
    Recipe("unanswerable", "how-to", "Ask something specific a real person would ask on this topic that the passage does not answer, though it sounds like it might. answer says the documents do not cover it. quote is the nearby text that sounds right but does not answer. absent_part is the whole question. search_terms are several words a document answering it would use.", outcome="unanswerable"),
    Recipe("conflicting", "fact", "Only if the two passages state different things about the same fact: ask about that fact, and quote each version, separated by ' || '. Old and new versions are not a conflict. Otherwise skip.", pair=True, tags=("conflicting",)),
]
