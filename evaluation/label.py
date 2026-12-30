# Kanwal's hand labels on written answers (DECISIONS 2026-11-08): the reference the judge is measured against in PR #5.
#   python -m evaluation.label --sample results/answers/<run>/answers.jsonl    pick the 60 answers to label (once)
#   python -m evaluation.label                                                  open the labeling page: http://localhost:8765
#   python -m evaluation.label --set holdout [--sample ...]   the same for 20 new answers the judge was never chosen or
#                                                             tuned on (Marina, PR #4; DECISIONS 2026-11-10)
# The sample follows a fixed rule (every trap question, the rest drawn with a fixed seed, setups spread evenly) and the page
# is blind: it never shows which setup wrote an answer, and the order is shuffled. Each click is saved at once, so labeling
# can stop and resume. Standard library only; nothing leaves the computer.
import argparse
import json
import random
import threading
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from evaluation.run import FASTAPI, ROOT, load_questions

SAMPLE = FASTAPI / "answer_sample.jsonl"              # the 60 answers, with their passages and the key
LABELS = FASTAPI / "answer_labels.jsonl"              # one line per click; the latest line for an item wins
N = 60
TRAP_TAGS = {"false-premise", "partly-answerable", "exclusion"}   # with every question the documents do not answer
                                                      # (GRADING_RULES section 10: the rows most likely to give unfaithful answers)
SEED = 42
HOLDOUT = {"sample": FASTAPI / "answer_holdout_sample.jsonl", "labels": FASTAPI / "answer_holdout_labels.jsonl", "n": 20,
           "seed": 2026}
PORT = 8765
FAITHFUL = ("yes", "no")
CORRECT = ("correct", "partly", "wrong")
SAVING = threading.Lock()                             # the page server answers on several threads


def is_trap(q):
    return not q["gold"] or bool(TRAP_TAGS & set(q.get("tags") or []))


def sample(answers, questions, n=N, seed=SEED):
    """Every trap question and normal ones drawn at random up to n, one answer each, the setups dealt out evenly (a shuffled
    round of all setups, repeated), then the order shuffled. The same inputs always give the same sample."""
    rng = random.Random(seed)
    traps = [q for q in questions if is_trap(q)]
    normal = [q for q in questions if not is_trap(q)]
    chosen = traps[:n] + rng.sample(normal, max(0, min(len(normal), n - len(traps))))
    setups = sorted({(a["chunking"], a["method"]) for a in answers})
    deal = []
    while len(deal) < len(chosen):
        deal += rng.sample(setups, len(setups))
    by_key = {(a["id"], a["chunking"], a["method"]): a for a in answers}
    out = []
    for q, (c, m) in zip(chosen, deal):
        a = by_key[(q["id"], c, m)]
        out.append({**a, "trap": is_trap(q), "expected_answer": q.get("expected_answer", ""),
                    "key_passages": [{"doc": g["doc"], "text": g["text"]} for g in q["gold"]], "key_note": q.get("note", "")})
    rng.shuffle(out)
    return [{"item": i, **r} for i, r in enumerate(out, 1)]


def holdout_sample(answers, questions, labeled, n=HOLDOUT["n"], seed=HOLDOUT["seed"]):
    """n answers none of the labeled 60 are: half from questions the 60 never used (all of them normal questions, since
    the 60 hold every trap question), half trap questions answered by a different setup than the one labeled, with an
    answer text unlike every labeled answer. Each row says which half it is in ("fresh_question"), never shown on the
    page. The same inputs always give the same sample."""
    rng = random.Random(seed)
    used = {r["id"]: (r["chunking"], r["method"]) for r in labeled}
    seen = {" ".join(r["answer"].split()) for r in labeled}
    by_q = {}
    for a in answers:
        if (a["chunking"], a["method"]) != used.get(a["id"]) and " ".join(a["answer"].split()) not in seen:
            by_q.setdefault(a["id"], []).append(a)
    fresh = [q for q in questions if q["id"] not in used and by_q.get(q["id"])]
    traps = [q for q in questions if q["id"] in used and is_trap(q) and by_q.get(q["id"])]
    half = n // 2
    if len(fresh) < half or len(traps) < n - half:
        raise SystemExit(f"Not enough new answers: {len(fresh)} fresh questions and {len(traps)} trap questions.")
    out = []
    for q in rng.sample(fresh, half) + rng.sample(traps, n - half):
        a = rng.choice(sorted(by_q[q["id"]], key=lambda a: (a["chunking"], a["method"])))
        out.append({**a, "trap": is_trap(q), "fresh_question": q["id"] not in used,
                    "expected_answer": q.get("expected_answer", ""),
                    "key_passages": [{"doc": g["doc"], "text": g["text"]} for g in q["gold"]], "key_note": q.get("note", "")})
    rng.shuffle(out)
    return [{"item": i, **r} for i, r in enumerate(out, 1)]


def blind(row):
    """What the page shows: everything but the setup, the search's own found / not-found score and the trap flag."""
    return {k: v for k, v in row.items()
            if k not in ("chunking", "method", "found", "trap", "fresh_question", "tokens_in", "tokens_out", "cost", "ms")}


def latest_labels():
    labels = {}
    if LABELS.exists():
        with SAVING:
            lines = open(LABELS, encoding="utf-8").readlines()
        for line in lines:
            r = json.loads(line)
            labels[r["item"]] = r
    return labels


def valid(label):
    item = label.get("item")
    return (type(item) is int and 1 <= item <= N and label.get("faithful") in FAITHFUL and label.get("correct") in CORRECT
            and isinstance(label.get("note", ""), str))


class Page(BaseHTTPRequestHandler):
    def send(self, code, body, kind="application/json"):
        data = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", f"{kind}; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/":
            self.send(200, (ROOT / "evaluation" / "label_page.html").read_text(encoding="utf-8"), "text/html")
        elif self.path == "/items":
            rows = [blind(json.loads(line)) for line in open(SAMPLE, encoding="utf-8")]
            self.send(200, json.dumps({"items": rows, "labels": latest_labels()}))
        else:
            self.send(404, "{}")

    def do_POST(self):
        # Only the page's own JSON request: a form or script on another site cannot send application/json here
        # without a preflight this server never answers.
        try:
            assert self.headers.get("Content-Type", "").startswith("application/json")
            label = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        except (AssertionError, TypeError, ValueError):
            return self.send(400, '{"error": "send a JSON label"}')
        if self.path != "/label" or not isinstance(label, dict) or not valid(label):
            return self.send(400, '{"error": "not a valid label"}')
        line = {"item": label["item"], "faithful": label["faithful"], "correct": label["correct"],
                "note": label.get("note", ""), "labeler": "Kanwal", "at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
        with SAVING, open(LABELS, "a", encoding="utf-8") as f:
            f.write(json.dumps(line, ensure_ascii=False) + "\n")
        self.send(200, json.dumps(line))

    def log_message(self, *args):                       # keep the console quiet
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", metavar="ANSWERS", help="pick the answers to label from this answers.jsonl")
    ap.add_argument("--set", choices=["main", "holdout"], default="main",
                    help="holdout: 20 new answers for measuring the judge on answers it was not chosen on")
    args = ap.parse_args()
    global SAMPLE, LABELS, N
    if args.set == "holdout":
        labeled = [json.loads(line) for line in open(SAMPLE, encoding="utf-8")]
        SAMPLE, LABELS, N = HOLDOUT["sample"], HOLDOUT["labels"], HOLDOUT["n"]
    if args.sample:
        if SAMPLE.exists():
            raise SystemExit(f"{SAMPLE.relative_to(ROOT)} exists: the sample is picked once, never redrawn.")
        answers = [json.loads(line) for line in open(args.sample, encoding="utf-8")]
        questions = load_questions("dev", "fastapi")
        rows = holdout_sample(answers, questions, labeled) if args.set == "holdout" else sample(answers, questions)
        with open(SAMPLE, "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        print(f"{len(rows)} answers to label ({sum(r['trap'] for r in rows)} trap questions) -> {SAMPLE.relative_to(ROOT)}")
        return
    print(f"Labeling page: http://127.0.0.1:{PORT}   (Ctrl+C to stop; every click is saved to {LABELS.relative_to(ROOT)})")
    ThreadingHTTPServer(("127.0.0.1", PORT), Page).serve_forever()   # threads: a browser holds spare connections open


if __name__ == "__main__":
    main()
