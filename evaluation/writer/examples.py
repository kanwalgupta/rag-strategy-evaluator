# Worked examples for the composer's writer: good questions with the passages behind them, and bad ones with a better version
# (Kanwal, DECISIONS 2026-11-05). Shown to the writer only, never to the checks. Rotated between calls so no one shape is copied.
# Spread examples: the corpus's own dev questions whose pieces sit in several files, Kanwal's first; generic ones where it has none.
# Chain examples: real human-written chain questions from HotpotQA (Yang et al., EMNLP 2018; CC BY-SA 4.0), as prompt examples
# only, never as test data. Bad examples are generic, written by Claude, on topics far from any corpus, so a link's own earlier
# question is never among them.
import json
import re

from evaluation.writer.settings import QUESTIONS

N_GOOD, N_BAD = 2, 2                                  # examples of each sort per call (Kanwal: two or three of each)
PART_CHARS = 300                                      # longest passage text shown per part of an example
MIN_PIECES, MAX_PIECES = 2, 4                         # as the composer's pieces per question

GOOD_SPREAD = [
    {"parts": ["Employees may carry over up to five unused vacation days into the next calendar year.",
               "Staff who have completed one year of service are entitled to sixteen weeks of paid parental leave.",
               "Up to ten paid sick days are available each year; a doctor's note is needed after three days in a row."],
     "question": "What kinds of paid leave can employees take?",
     "why": "It asks about one thing as a whole, in the person's own words; the pages fill in the parts."},
    {"parts": ["The settlement began in 1782 as a trading post where the two rivers meet.",
               "The arrival of the railway in 1871 turned the town into the main hub for grain shipments in the region.",
               "The state university opened its first campus here in 1924, doubling the population within a decade."],
     "question": "How did the town grow from a trading post into a regional center?",
     "why": "One real question; no single page tells the whole story, and the question does not list the steps."},
]
GOOD_CHAIN = [
    {"parts": ["The team played its home games at the Androscoggin Bank Colisée.",
               "The Androscoggin Bank Colisée is a 4,000 capacity (3,677 seated) multi-purpose arena, in Lewiston, Maine, that opened in 1958."],
     "question": "The arena where the Lewiston Maineiacs played their home games can seat how many people?",
     "why": "The reader must first find the arena's name in one passage; the question describes it the short way a person would."},
    {"parts": ["Ralph Franklin Hefferline was a psychology professor at Columbia University.",
               "Columbia University is a private Ivy League research university in Upper Manhattan, New York City."],
     "question": "Ralph Hefferline was a psychology professor at a university that is located in what city?",
     "why": "The hidden thing (the university) is found in the first passage and is not the main subject of the documents."},
    {"parts": ["Seven Brief Lessons on Physics is a short book by the Italian physicist Carlo Rovelli.",
               "Carlo Rovelli is an Italian theoretical physicist and writer who has worked in Italy, the United States and since 2000, in France."],
     "question": "Seven Brief Lessons on Physics was written by an Italian physicist that has worked in France since what year?",
     "why": "A natural two-step lookup: who wrote the book, then a fact about that person."},
    {"parts": ["Kasper Schmeichel is a Danish professional footballer. He is the son of former Manchester United and Danish "
               "international goalkeeper Peter Schmeichel.",
               "Peter Schmeichel was voted the IFFHS World's Best Goalkeeper in 1992 and 1993."],
     "question": "What was the father of Kasper Schmeichel voted to be by the IFFHS in 1992?",
     "why": "'The father of Kasper Schmeichel' is how a person would refer to him; the reader must find the name first."},
]
BAD_SPREAD = [
    {"parts": ["Employees may carry over up to five unused vacation days into the next calendar year.",
               "Up to ten paid sick days are available each year.",
               "Staff who have completed one year of service are entitled to sixteen weeks of paid parental leave."],
     "question": "What are the rules for vacation days, sick days and parental leave?",
     "why": "It lists the parts the writer was shown, so it reads like three questions glued together.",
     "better": "What kinds of paid leave can employees take?"},
    {"parts": ["Expense claims are submitted through the finance portal within 30 days of purchase.",
               "Overtime must be approved in advance by the employee's line manager."],
     "question": "How do I submit an expense claim and who approves overtime?",
     "why": "Two separate needs joined with 'and'; no one has both in one situation.",
     "better": "skip: these parts serve two different needs"},
    {"parts": ["The railway reached the town in 1871.",
               "The town's football club was founded in 1903 and plays at Riverside Park."],
     "question": "How did the railway and the football club shape the town?",
     "why": "The parts share only the town's name; they do not answer one real question together.",
     "better": "skip: the parts are on unrelated topics"},
]
BAD_CHAIN = [
    {"parts": ["The handbook applies to every employee of Northwind Ltd.",
               "Northwind Ltd employs about 1,200 people in four countries."],
     "question": "How many people work for the company this handbook applies to?",
     "why": "The hidden thing is the main subject of all the documents, so no reader needs the first passage to know what is meant.",
     "better": "skip: the linking name is the documents' main subject"},
    {"parts": ["The novel Silent River was written by Jane Holt in 1950.", "Jane Holt was born in Lisbon."],
     "question": "Where was the person who wrote the 1950 novel that sold well and was set by a river born?",
     "why": "The description is longer and stranger than anything a person would say.",
     "better": "Where was the author of Silent River born?"},
    {"parts": ["To install the printer, run the setup program from the shared drive.",
               "The default paper tray is set under Printer settings, Trays."],
     "question": "After installing the printer from the shared drive, how do I set its default tray?",
     "why": "Two steps done one after the other; the second does not need anything the first one finds.",
     "better": "skip: not a chain, just two steps in a row"},
]


# Joining words of a second ask, in any document's questions ('…, and did it…', '…, and in what field?'; comparison sample, 2026-11-07)
TWO_ASKS = re.compile(r"\?.*\?|,? and (then )?(how|what|which|why|who|when|where|is|are|does|do|did|can|was|were|has|have|had|will|would|"
                      r"should|could|(in|for|on|by|with) (what|which|whom))\b", re.I)


def one_ask(question):
    """One question, not two joined: some real questions ask two things ('…, and how do I read it?'), the shape we reject."""
    return not TWO_ASKS.search(question)


def corpus_spread():
    """The corpus's own dev questions whose pieces sit in different files, with the passage text of each piece (its first
    copy): one question, MIN to MAX pieces, so the examples show the shape the checks accept. Kanwal's first. Empty for a set
    that has none."""
    out = []
    for r in (json.loads(line) for line in open(QUESTIONS, encoding="utf-8")):
        pieces = {}
        for g in r.get("gold") or []:
            pieces.setdefault(g.get("piece", 0), []).append(g)
        files = [{g["doc"] for g in gs} for gs in pieces.values()]
        if (r.get("split") == "dev" and MIN_PIECES <= len(pieces) <= MAX_PIECES and not set.intersection(*files)
                and one_ask(r["question"])):
            out.append({"parts": [gs[0]["text"] for gs in pieces.values()], "question": r["question"], "hand": r.get("source") == "hand-written",
                        "why": "It asks about one thing as a whole; the pages fill in the parts."})
    out.sort(key=lambda e: not e["hand"])
    return out


def show(e, label):
    parts = "\n".join(f"  Part {i} (page {i}): \"{p[:PART_CHARS].strip()}\"" for i, p in enumerate(e["parts"], 1))
    text = f"{label}\n{parts}\n  Question: \"{e['question']}\"\n  Why: {e['why']}"
    return text + (f"\n  Better: {e['better']}" if "better" in e else "")


def pick(kind, rng, own=None):
    """The examples block for one call: N_GOOD good and N_BAD bad, drawn afresh each time."""
    good = (own or []) + GOOD_SPREAD if kind == "spread" else GOOD_CHAIN
    bad = BAD_SPREAD if kind == "spread" else BAD_CHAIN
    blocks = [show(e, "GOOD example (other documents: copy the shape only, never the topic or wording)")
              for e in rng.sample(good, min(N_GOOD, len(good)))]
    blocks += [show(e, "BAD example") for e in rng.sample(bad, min(N_BAD, len(bad)))]
    return "\n\n".join(blocks)
