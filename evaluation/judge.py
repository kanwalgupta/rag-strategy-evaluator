# The answer judge (stage D; DECISIONS 2026-11-09, "Judge choice for PR #5: accuracy first"). Two separate calls per answer:
# faithful (the answer split into claims, each checked against the passages the writer saw, with a quote or NOT GIVEN) and
# correct (the answer against the key). Prompts are versioned files. Every candidate model runs the same prompts on Kanwal's
# 60 labeled answers; each answer is judged REPEATS times and the majority counts, because current models run at their
# provider's default temperature (Claude accepts no other; Google advises against lowering it for Gemini 3 and later), and
# even temperature 0 is not repeatable. The models read language only: whether an answer is faithful is derived in Python
# from the claim verdicts and the quotes found in the passages, and every agreement number is plain Python.
#   python -m evaluation.judge --models gemini-3.8-flash --items 2 --budget 1     a small paid sample, then read the trace
#   python -m evaluation.judge --budget 15                                        all candidates on all 60 labels
import argparse
import ast
import json
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from evaluation.answers import numbered
from evaluation.run import ROOT
from evaluation.writer import trace
from evaluation.writer.settings import PROFILES

FAITHFUL_PROMPT = ROOT / "prompts" / "judge_faithful_v1.txt"   # versioned files; a changed prompt gets a new file
CORRECT_PROMPT = ROOT / "prompts" / "judge_correct_v2.txt"   # v2 adds two lines of the labeling page's rubric (2026-11-09)
SAMPLE = ROOT / "evaluation" / "fastapi" / "answer_sample.jsonl"
LABELS = ROOT / "evaluation" / "fastapi" / "answer_labels.jsonl"
CANDIDATES = ["gemini-3.8-flash", "gemini-4-argon", "claude-sonnet-5-5"]   # DECISIONS 2026-11-09
PRICES = {"gemini-3.8-flash": (0.75, 3.75),           # dollars per million tokens in / out (thinking counts as out);
          "gemini-4-argon": (2.0, 10.0),              # Google's list prices, intro rates until Nov 30 (Argon) and Dec 31 (Flash)
          "claude-sonnet-5-5": (2.0, 10.0)}           # as evaluation/writer/mark.py counts Sonnet
REPEATS = 3                                           # judgments per answer; the majority counts (a setting)
AT_ONCE = 8                                           # calls in flight
CALL_SECONDS, TRIES = 180, 6                          # one Gemini call's time limit, and tries before it counts as missing
NOT_INDEPENDENT = {3}                                 # item 3 was Claude's worked example before Kanwal labeled it (log, 2026-11-08)
GRADES = ["wrong", "partly", "correct"]               # in order, so a three-way split takes the middle one
ACCOUNT_WORDS = ("spending cap", "spend cap", "outstanding balance", "prepay", "credit balance", "credits")


class AccountError(RuntimeError):
    """The provider refuses for the account (no credit left, a spend cap, a bad key). Retrying can't help, so the run stops at
    once and keeps what it has (2026-11-09: an empty prepaid balance was answered 'HTTP 429' and retried for 50 minutes)."""


class Claim(BaseModel):
    claim: str
    about_passages: bool
    reasoning: str
    quote: str
    verdict: Literal["SUPPORTED", "NOT GIVEN", "CONTRADICTED"]


class Faithful(BaseModel):
    claims: list[Claim]


class Point(BaseModel):
    point: str
    in_answer: Literal["yes", "partly", "no", "contradicted"]
    in_passages: bool
    needed: bool


class Correct(BaseModel):
    points: list[Point]
    reasoning: str
    verdict: Literal["correct", "partly", "wrong"]


def load_sample(path=SAMPLE):
    """The 60 labeled answers. The sample file keeps lists and flags as text, so they are read back here."""
    rows = []
    for r in map(json.loads, open(path, encoding="utf-8")):
        r = dict(r)
        r["item"] = int(r["item"])
        if isinstance(r["passages"], str):
            r["passages"] = ast.literal_eval(r["passages"])
        r["trap"] = r["trap"] in (True, "True")
        rows.append(r)
    return rows


def label_sets(path=LABELS):
    """Kanwal's labels three ways (DECISIONS 2026-11-09): final (the last line per item), independent (the first line,
    before any check) and never changed (items whose label stayed as first given). Item 3 is left out of the last two."""
    first, last, changed = {}, {}, set()
    for r in map(json.loads, open(path, encoding="utf-8")):
        lab = (r["faithful"], r["correct"])
        first.setdefault(r["item"], lab)
        if lab != first[r["item"]]:
            changed.add(r["item"])
        last[r["item"]] = lab
    independent = {i: v for i, v in first.items() if i not in NOT_INDEPENDENT}
    never = {i: v for i, v in first.items() if i not in changed and i not in NOT_INDEPENDENT}
    return {"final": last, "independent": independent, "never changed": never}


def squash(s):
    return re.sub(r"\s+", " ", s).strip()


def quote_found(quote, passages):
    """An exact quote, spaces aside, in one of the passages the writer saw."""
    q = squash(quote)
    return bool(q) and any(q in squash(p["text"]) for p in passages)


def is_faithful(result, passages):
    """Faithful only when every claim is SUPPORTED, and every supported claim about the subject has its quote in a passage
    (no quote means NOT GIVEN). A claim about what the passages leave out has no words to quote. An answer with no claims
    (a refusal) says nothing unsupported."""
    return all(c.verdict == "SUPPORTED" and (c.about_passages or quote_found(c.quote, passages)) for c in result.claims)


def majority_faithful(votes):
    return Counter(votes).most_common(1)[0][0] if votes else None


def majority_grade(votes):
    """The most common grade. On a tie, the middle of the tied grades: correct against wrong, or a three-way split, gives
    partly; two neighbours (partly against correct) give the lower one."""
    if not votes:
        return None
    counts = Counter(votes)
    top = max(counts.values())
    tied = sorted(GRADES.index(g) for g, n in counts.items() if n == top)
    return GRADES[(tied[0] + tied[-1]) // 2]


def kappa(pairs):
    """Cohen's kappa for (human, judge) pairs: agreement after removing what chance alone would give."""
    n = len(pairs)
    if not n:
        return None
    seen = sum(h == j for h, j in pairs) / n
    hs, js = Counter(h for h, _ in pairs), Counter(j for _, j in pairs)
    chance = sum(hs[k] * js[k] for k in hs) / (n * n)
    return None if chance == 1 else (seen - chance) / (1 - chance)


def scores(judged, labels, rows):
    """Agreement, recall on unfaithful and kappa for faithful; agreement and kappa for correct; per group. Plain Python."""
    trap = {r["item"]: r["trap"] for r in rows}
    out = []
    for group, keep in (("all", lambda i: True), ("trap", lambda i: trap[i]), ("other", lambda i: not trap[i])):
        items = [i for i in labels if i in judged and keep(i)]
        f = [(labels[i][0], judged[i]["faithful"]) for i in items if judged[i]["faithful"] is not None]
        c = [(labels[i][1], judged[i]["correct"]) for i in items if judged[i]["correct"] is not None]
        bad = [j for h, j in f if h == "no"]
        out.append({"group": group, "n": len(items),
                    "faithful_agreement": sum(h == j for h, j in f) / len(f) if f else None,
                    "unfaithful_by_hand": len(bad),
                    "recall_on_unfaithful": sum(j == "no" for j in bad) / len(bad) if bad else None,
                    "faithful_kappa": kappa(f),
                    "correct_agreement": sum(h == j for h, j in c) / len(c) if c else None,
                    "correct_kappa": kappa(c)})
    return out


def messages_for(row, audience, prompts=None):
    """The two calls' (system, user) texts. prompts = (faithful prompt file, correct prompt file), a config's; default:
    FAITHFUL_PROMPT and CORRECT_PROMPT."""
    faithful_prompt, correct_prompt = prompts or (FAITHFUL_PROMPT, CORRECT_PROMPT)
    passages = numbered(row["passages"])
    faithful = (Path(faithful_prompt).read_text(encoding="utf-8").replace("{audience}", audience),
                f"Passages shown to the writer:\n\n{passages}\n\nQuestion: {row['question']}\n\nAnswer to check:\n{row['answer']}")
    correct = (Path(correct_prompt).read_text(encoding="utf-8").replace("{audience}", audience),
               f"Passages shown to the writer:\n\n{passages}\n\nQuestion: {row['question']}\n\nExpected answer (the key):\n"
               f"{row['expected_answer']}\n\nAnswer to grade:\n{row['answer']}")
    return faithful, correct


def judge_row(ask, model, row, audience, repeats=REPEATS, reuse=None, prompts=None):
    """One answer, judged `repeats` times by one model: each run's verdicts and the majority. `reuse`: an earlier run's
    record for this answer and model, whose faithful verdicts are kept, so only the correct call is asked again.
    prompts: see messages_for."""
    (fs, fu), (cs, cu) = messages_for(row, audience, prompts)
    runs = []
    for k in range(repeats):
        if reuse:
            run = {key: reuse["runs"][k][key] for key in ("faithful", "claims", "quotes_missing")}
        else:
            f = ask(model, fs, fu, Faithful)
            run = {"faithful": None if f is None else ("yes" if is_faithful(f, row["passages"]) else "no"),
                   "claims": [x.model_dump() for x in f.claims] if f else None,
                   "quotes_missing": sum(1 for x in f.claims if x.verdict == "SUPPORTED" and not x.about_passages
                                         and not quote_found(x.quote, row["passages"])) if f else None}
        c = ask(model, cs, cu, Correct)
        runs.append({**run, "correct": None if c is None else c.verdict,
                     "points": [x.model_dump() for x in c.points] if c else None, "reason": c.reasoning if c else None})
    fv = [r["faithful"] for r in runs if r["faithful"]]
    cv = [r["correct"] for r in runs if r["correct"]]
    return {"item": row["item"], "id": row["id"], "model": model, "faithful": majority_faithful(fv), "correct": majority_grade(cv),
            "same_every_run": len(set(fv)) == 1 and len(set(cv)) == 1 and len(fv) == len(cv) == repeats, "runs": runs}


def resolve_refs(schema):
    """A JSON schema with its $defs written in place, for APIs that don't follow references."""
    defs = schema.pop("$defs", {})

    def walk(x):
        if isinstance(x, dict):
            if "$ref" in x:
                return walk(dict(defs[x["$ref"].split("/")[-1]]))
            return {k: walk(v) for k, v in x.items()}
        if isinstance(x, list):
            return [walk(v) for v in x]
        return x
    return walk(schema)


class Spend:
    """Tokens and dollars per model, from each reply's own token counts."""
    def __init__(self):
        self.tokens = Counter()

    def add(self, model, tokens_in, tokens_out):
        self.tokens[(model, "in")] += tokens_in
        self.tokens[(model, "out")] += tokens_out

    def dollars(self, model=None):
        return sum(self.tokens[(m, "in")] * p[0] / 1e6 + self.tokens[(m, "out")] * p[1] / 1e6
                   for m, p in PRICES.items() if model in (None, m))


def make_ask(spend):
    """The real judges. Gemini through Google's REST API (structured output, no SDK needed), Claude through the Anthropic SDK.
    Every call is traced, with the model version the provider reports."""
    import http.client
    import os
    import urllib.error
    import urllib.request

    import anthropic

    from evaluation.env import load_env
    load_env()
    claude = anthropic.Anthropic(max_retries=8)

    def gemini(model, system, user, schema):
        body = {"systemInstruction": {"parts": [{"text": system}]}, "contents": [{"role": "user", "parts": [{"text": user}]}],
                "generationConfig": {"responseMimeType": "application/json",
                                     "responseJsonSchema": resolve_refs(schema.model_json_schema())}}
        req = urllib.request.Request(f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                                     data=json.dumps(body).encode(), method="POST",
                                     headers={"Content-Type": "application/json", "x-goog-api-key": os.environ["GEMINI_API_KEY"]})
        r = None
        for attempt in range(TRIES):
            try:
                r = json.load(urllib.request.urlopen(req, timeout=CALL_SECONDS))
                break
            except urllib.error.HTTPError as e:                    # busy (Gemini 3.8 Flash answered 503 'high demand', 2026-11-09)
                try:
                    detail = e.read().decode("utf-8", "replace")[:500]
                except Exception:
                    detail = ""
                error = f"HTTP {e.code}: {detail}"                 # Google's reason goes into the trace, not only the code
                if e.code in (401, 403) or (e.code == 429 and any(w in detail.lower() for w in ACCOUNT_WORDS)) or \
                        (e.code == 400 and "api_key_invalid" in detail.lower()):   # Google's answer to a bad key
                    trace.record("judge call stopped", model=model, error=error, prompt=user)
                    raise AccountError(error) from None
                if e.code not in (429, 500, 503):
                    trace.record("judge call failed", model=model, error=error, prompt=user)
                    raise
            except (OSError, http.client.HTTPException, ValueError) as e:   # hung, dropped (RemoteDisconnected, 2026-11-09)
                error = type(e).__name__                                    # or cut-off replies are retried, not fatal
            if attempt < TRIES - 1:                                # no wait after the last try
                time.sleep(min(60, 2 ** attempt))
        if r is None:                                              # kept as a missing verdict and counted, never a crash
            trace.record("judge call failed", model=model, error=error[:500], tries=TRIES, prompt=user)
            return None
        u = r.get("usageMetadata", {})
        out = u.get("candidatesTokenCount", 0) + u.get("thoughtsTokenCount", 0)
        spend.add(model, u.get("promptTokenCount", 0), out)
        parts = r["candidates"][0]["content"].get("parts", []) if r.get("candidates") else []
        text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
        try:
            parsed = schema.model_validate_json(text)
        except Exception:
            parsed = None
        trace.record("judge", model=model, version=r.get("modelVersion"), prompt=user, reply=trace.reply_of(parsed),
                     raw=None if parsed else text[:2000], finish=r["candidates"][0].get("finishReason") if r.get("candidates") else None,
                     tokens_in=u.get("promptTokenCount", 0), tokens_out=out)
        return parsed

    def sonnet(model, system, user, schema):
        try:                                                       # the client already retried 8 times
            r = claude.messages.parse(model=model, max_tokens=16000, system=system, messages=[{"role": "user", "content": user}],
                                      output_format=schema, output_config={"effort": "high"})
        except anthropic.APIError as e:
            error = f"{type(e).__name__}: {e}"[:500]
            if isinstance(e, (anthropic.AuthenticationError, anthropic.PermissionDeniedError)) or \
                    any(w in str(e).lower() for w in ACCOUNT_WORDS):
                trace.record("judge call stopped", model=model, error=error, prompt=user)
                raise AccountError(error) from None
            trace.record("judge call failed", model=model, error=error, prompt=user)
            return None
        spend.add(model, r.usage.input_tokens, r.usage.output_tokens)
        parsed = None if r.stop_reason in ("refusal", "max_tokens") else r.parsed_output
        trace.record("judge", model=model, version=r.model, prompt=user, reply=trace.reply_of(parsed), stop=r.stop_reason,
                     tokens_in=r.usage.input_tokens, tokens_out=r.usage.output_tokens)
        return parsed

    return lambda model, system, user, schema: (gemini if model.startswith("gemini") else sonnet)(model, system, user, schema)


def report(models, judged_by_model, label_sets_, rows, spend, out, reused=""):
    lines = ["# Judge test on the 60 hand-labeled answers", "",
             f"Prompts: `{FAITHFUL_PROMPT.name}`, `{CORRECT_PROMPT.name}`; {REPEATS} runs per answer, majority counts; "
             "default temperature (see DECISIONS 2026-11-09)."
             + (f" Faithful verdicts reused from `{reused}` (not asked again); spend below is the correct calls only." if reused else ""), "",
             "Faithful: agreement with Kanwal (the bar is 80%), recall on unfaithful (of the answers he marked unfaithful, how many "
             "the judge also flagged; a low recall fails the judge whatever the agreement), Cohen's kappa. Correct: agreement and kappa "
             "over correct / partly / wrong.", ""]
    rows_csv = []
    for name, labels in label_sets_.items():
        lines += [f"## Against the {name} labels", "",
                  "| model | group | n | faithful agree | unfaithful (hand) | recall on unfaithful | faithful kappa | correct agree | correct kappa | same every run |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for m in models:
            judged = judged_by_model[m]
            for s in scores(judged, labels, rows):
                items = [i for i in labels if i in judged]
                same = sum(judged[i]["same_every_run"] for i in items) / len(items) if items else None
                f = lambda x: "-" if x is None else f"{x:.0%}" if isinstance(x, float) else str(x)
                k = lambda x: "-" if x is None else f"{x:.2f}"
                lines.append(f"| {m} | {s['group']} | {s['n']} | {f(s['faithful_agreement'])} | {s['unfaithful_by_hand']} | "
                             f"{f(s['recall_on_unfaithful'])} | {k(s['faithful_kappa'])} | {f(s['correct_agreement'])} | "
                             f"{k(s['correct_kappa'])} | {f(same) if s['group'] == 'all' else ''} |")
                rows_csv.append({"labels": name, "model": m, **s})
        lines.append("")
    lines += ["## Missing verdicts", "", "A call that failed after its retries, or a reply that didn't fit the format, is counted "
              "here and left out of the majority; an answer with no verdict at all is left out of the scores above.", ""]
    for m in models:
        runs = [r for v in judged_by_model[m].values() for r in v["runs"]]
        lines.append(f"- {m}: {sum(r['faithful'] is None for r in runs)} faithful and {sum(r['correct'] is None for r in runs)} "
                     f"correct runs missing of {len(runs)}; answers judged: {len(judged_by_model[m])}")
    lines += ["", "## Spend", ""] + [f"- {m}: ${spend.dollars(m):.2f}" for m in models] + [f"- total: ${spend.dollars():.2f}", ""]
    (out / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    (out / "scores.json").write_text(json.dumps(rows_csv, indent=1), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(CANDIDATES))
    ap.add_argument("--items", type=int, default=0, help="the first n labeled answers only (a sample)")
    ap.add_argument("--ids", default="", help="these item numbers only, comma separated (a sample)")
    ap.add_argument("--repeats", type=int, default=REPEATS)
    ap.add_argument("--budget", type=float, required=True, help="no new answer is started once this many dollars are spent")
    ap.add_argument("--reuse-faithful", default="", help="an earlier run's folder: keep its faithful verdicts, ask only correct")
    a = ap.parse_args()
    earlier = {}
    if a.reuse_faithful:
        for v in map(json.loads, open(ROOT / a.reuse_faithful / "verdicts.jsonl", encoding="utf-8")):
            earlier[(v["model"], v["item"])] = v
    models = a.models.split(",")
    rows = sorted(load_sample(), key=lambda r: r["item"])
    rows = [r for r in rows if not a.ids or str(r["item"]) in a.ids.split(",")][: a.items or None]
    out = ROOT / "results" / f"{datetime.now():%Y-%m-%d_%H%M%S}_judge"
    out.mkdir(parents=True)
    print("trace:", trace.start(out, "judge"))
    spend = Spend()
    ask = make_ask(spend)
    audience = PROFILES["fastapi"]["audience"]
    judged_by_model = {m: {} for m in models}

    def one(job):
        m, row = job
        if spend.dollars() >= a.budget:
            return None
        if a.reuse_faithful and (m, row["item"]) not in earlier:
            raise SystemExit(f"{a.reuse_faithful} has no verdict for {m} item {row['item']}")
        return judge_row(ask, m, row, audience, a.repeats, earlier.get((m, row["item"])))
    with ThreadPoolExecutor(AT_ONCE) as ex, open(out / "verdicts.jsonl", "w", encoding="utf-8") as f:
        for v in ex.map(one, [(m, r) for m in models for r in rows]):
            if v is None:
                continue
            judged_by_model[v["model"]][v["item"]] = v
            f.write(json.dumps(v, ensure_ascii=False) + "\n")
            f.flush()
            print(f"{v['model']:18} item {v['item']:2}  faithful {v['faithful']}  correct {v['correct']}  ${spend.dollars():.2f}", flush=True)
    sets = {k: {i: lab for i, lab in labs.items() if i in {r['item'] for r in rows}} for k, labs in label_sets().items()}
    report(models, judged_by_model, sets, rows, spend, out, a.reuse_faithful)
    print(f"saved: {out}  (REPORT.md); spent ${spend.dollars():.2f}")


if __name__ == "__main__":
    main()
