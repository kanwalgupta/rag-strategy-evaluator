# Worked examples for the composer's writer: good questions with the passages behind them, and bad ones with a better version
# (Kanwal, DECISIONS 2026-11-05). Shown to the writer only, never to the checks. Rotated between calls so no one shape is copied.
# Spread examples: the corpus's own dev questions whose pieces sit in several files, Kanwal's first; generic ones where it has none.
# Chain examples: real human-written chain questions from HotpotQA (Yang et al., EMNLP 2018; CC BY-SA 4.0), as prompt examples
# only, never as test data. Bad examples are generic, written by Claude, on topics far from any corpus, so a link's own earlier
# question is never among them.
import json
import re

from evaluation.writer import prompts
from evaluation.writer.settings import QUESTIONS

N_GOOD, N_BAD = 2, 2                                  # examples of each sort per call (Kanwal: two or three of each)
PART_CHARS = 300                                      # longest passage text shown per part of an example
MIN_PIECES, MAX_PIECES = 2, 4                         # as the composer's pieces per question

EXAMPLES = prompts.FOLDER / "examples_v1.json"        # the examples and their labels: a versioned prompt file (DECISIONS section 4)
_SHOWN = json.loads(prompts.text(EXAMPLES))
GOOD_SPREAD, GOOD_CHAIN = _SHOWN["good_spread"], _SHOWN["good_chain"]
BAD_SPREAD, BAD_CHAIN = _SHOWN["bad_spread"], _SHOWN["bad_chain"]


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
                        "why": _SHOWN["own_why"]})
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
    blocks = [show(e, _SHOWN["good_label"]) for e in rng.sample(good, min(N_GOOD, len(good)))]
    blocks += [show(e, _SHOWN["bad_label"]) for e in rng.sample(bad, min(N_BAD, len(bad)))]
    return "\n\n".join(blocks)
