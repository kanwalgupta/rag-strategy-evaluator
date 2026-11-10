# Two wording faults of comparison questions, checked by JEV before any paid check (DECISIONS 2026-11-09, "Comparison-question
# checks by several narrow angles"). The strict review found questions that give away their options ("Which plate setting built
# the Alps versus the Himalayas: Africa-Eurasia compression or India-Asia collision?") and questions that ask two in one ("Does X
# ..., or does Y ...?"). Each fault is asked as 3 narrow yes/no questions from different angles, every one phrased so that yes
# means the fault, and Python adds the answers up: a majority of a fault's angles saying yes rejects the question (as in
# CheckEval, arXiv 2403.18771). One broad question per fault is kept as the baseline the angles are measured against
# (evaluation/writer/wording_measure.py). JEV only answers; the counting is here, in plain Python. No thresholds tuned to the
# reviewed questions: a JEV answer is yes above 0.5 and no below it.
from evaluation.writer import prompts, trace

P = prompts.FOLDER
NAMES = {"options": "gives away its options", "two_asks": "asks two questions in one"}
ANGLE_FILES = {                                       # fault -> angle -> versioned prompt file (DECISIONS section 4)
    "options": {"lists": P / "wording_options_lists_v1.txt", "match": P / "wording_options_match_v1.txt",
                "leads": P / "wording_options_leads_v1.txt"},
    # one angle, chosen by measurement (DECISIONS 2026-11-09, "Choosing the wording-gate referees by measurement"): on 45
    # blind-labeled questions it caught all 8 two-in-one questions and rejected 3 of 37 good ones; the 3 angles made 10
    # mistakes, because "half" says yes to almost every comparison. The other angles' files stay for the measurement script.
    "two_asks": {"answers": P / "wording_two_asks_answers_v1.txt"},
}
OLD_TWO_ASKS = {"half": P / "wording_two_asks_half_v1.txt", "joined": P / "wording_two_asks_joined_v1.txt"}
SINGLE_FILES = {"options": P / "wording_options_single_v1.txt", "two_asks": P / "wording_two_asks_single_v1.txt"}
ANGLES = {f: {a: prompts.text(p) for a, p in angles.items()} for f, angles in ANGLE_FILES.items()}
OLD = {a: prompts.text(p) for a, p in OLD_TWO_ASKS.items()}
SINGLE = {f: {"single": prompts.text(p)} for f, p in SINGLE_FILES.items()}
# The confirmation tag (DECISIONS 2026-11-09, "Nested referee and confirmation checks agreed"): one more yes/no question in the
# same JEV call. Yes tags the row "confirmation"; it never rejects, and it is not part of either fault's tally. Measured on 45
# blind-labeled questions: it never tagged wrongly and missed 8 of 22.
CONFIRMATION_FILE = P / "wording_confirmation_v1.txt"
CONFIRMATION = prompts.text(CONFIRMATION_FILE)
TAG_KEY = "confirmation"
METHOD = "angles"                                     # what the gate uses; "single" is the baseline, chosen by the measurement
TRIES = 3                                             # a failed JEV call is tried this many times, then its answers are missing
PRICE = 0.042                                         # dollars per million JEV input tokens: the price the writer uses (unconfirmed)


def asked(method):
    """fault -> {angle: question} for one method."""
    if method not in ("angles", "single"):
        raise ValueError(f"method is 'angles' or 'single', not {method!r}")
    return ANGLES if method == "angles" else SINGLE


def request(query, method):
    """The one JEV call a method makes: (state, questions). Each question is a plain yes/no (noul) named fault_angle, and the
    confirmation tag's question comes last."""
    questions = {key(f, a): {"type": "noul", "instructions": text} for f, angles in asked(method).items() for a, text in angles.items()}
    questions[TAG_KEY] = {"type": "noul", "instructions": CONFIRMATION}
    return {"question": query}, questions


def key(fault, angle):
    return f"{fault}_{angle}"


def answer(p):
    """JEV's probability of yes as yes (True), no (False) or no answer (None): a missing reply, or exactly 0.5, is neither."""
    if not isinstance(p, (int, float)) or isinstance(p, bool) or p != p or p == 0.5:
        return None
    return p > 0.5


def tally(replies):
    """A fault's angle answers added up. More than half of the angles yes: 'fault'; more than half no: 'clear'; anything else
    (a tie, or too many missing replies to make a majority) is 'undecided', never quietly a pass or a fail."""
    replies = list(replies)
    yes, no = sum(r is True for r in replies), sum(r is False for r in replies)
    n = len(replies)
    verdict = "fault" if n and yes * 2 > n else "clear" if n and no * 2 > n else "undecided"
    return {"yes": yes, "no": no, "none": n - yes - no, "verdict": verdict}


def ask_jev(jev, state, questions, tries=TRIES):
    """One JEV call, tried up to `tries` times. Returns ({name: probability or None}, input tokens, error or '')."""
    error = ""
    for _ in range(tries):
        try:
            r = jev.system_one(state=state, questions=questions)
        except Exception as e:                        # a failed call is retried, then its answers count as missing
            error = f"{type(e).__name__}: {str(e)[:160]}"
            continue
        usage = getattr(r, "usage", None)
        tokens = (getattr(usage, "input_tokens", 0) or 0) if usage else 0
        got = getattr(r, "answers", None) or {}
        return {name: getattr(got.get(name), "noul", None) for name in questions}, tokens, ""
    return {name: None for name in questions}, 0, error


def judge(query, jev, method=METHOD):
    """Both faults for one question by one method: each angle's probability and answer, and each fault's tally."""
    state, questions = request(query, method)
    got, tokens, error = ask_jev(jev, state, questions)
    trace.record("JEV wording", question=query, method=method, asked={k: q["instructions"] for k, q in questions.items()},
                 replies=got, tokens=tokens, error=error)
    faults = {}
    for f, angles in asked(method).items():
        shown = {a: {"p": got[key(f, a)], "answer": {True: "yes", False: "no", None: "none"}[answer(got[key(f, a)])]}
                 for a in angles}
        faults[f] = {"angles": shown, **tally(answer(x["p"]) for x in shown.values())}
    tag = {"p": got[TAG_KEY], "answer": {True: "yes", False: "no", None: "none"}[answer(got[TAG_KEY])]}
    return {"method": method, "faults": faults, "confirmation": tag, "calls": 1, "tokens": tokens, "error": error}


def tagged(result):
    """The question is a confirmation question: JEV said yes (above 0.5). A no, or no reply, leaves it untagged."""
    return result["confirmation"]["answer"] == "yes"


def verdict(result):
    """(ok, reason) from a judged result: any fault found, or not decided, rejects the question."""
    def counts(t):
        return f"yes {t['yes']}, no {t['no']}, no reply {t['none']} of {len(t['angles'])} {result['method']}"
    faults = result["faults"]
    for f, t in faults.items():                       # a fault found is named before a fault left undecided
        if t["verdict"] == "fault":
            return False, f"wording, {NAMES[f]}: {counts(t)}"
    for f, t in faults.items():
        if t["verdict"] != "clear":
            return False, f"wording, not decided whether it {NAMES[f]}: {counts(t)}{'; ' + result['error'] if result['error'] else ''}"
    return True, "kept"


def summary(result):
    """One line for a kept row's note: every angle's answer, so the check can be read angle by angle."""
    parts = [f"{NAMES[f]} {t['yes']} of {len(t['angles'])} yes (" + ", ".join(f"{a} {x['answer']}" for a, x in t["angles"].items()) + ")"
             for f, t in result["faults"].items()]
    parts.append(f"states a claim to confirm or deny {result['confirmation']['answer']}")
    return f"Wording check (JEV, {result['method']}): " + "; ".join(parts) + "."


def gate(query, jev, method=METHOD):
    """The gate for one comparison question: (ok, reason, result). The result goes into the trace whether kept or not."""
    result = judge(query, jev, method)
    ok, why = verdict(result)
    trace.record("comparison wording", question=query, method=method, outcome=why, faults=result["faults"],
                 confirmation=result["confirmation"], tokens=result["tokens"], error=result["error"])
    return ok, why, result
