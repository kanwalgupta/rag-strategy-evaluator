# Confirmation questions (DECISIONS 2026-11-09, "Comparison review 4, confirmation questions, and pooling"): a question that
# states a claim and asks the reader to confirm or deny it ("Does HTTPBasic give me a username/password object, while
# OAuth2PasswordBearer gives me just a token string?"). Kept and tagged "confirmation", so the report shows them apart: keyword
# search finds them more easily, because the question carries the answer's own words. Plain Python, shared by the question
# writer (which reads the verdict of the answer key) and the run command (which counts Yes and No per question group).
import re

TAG = "confirmation"
VERDICT = re.compile(r"(Yes|No)(?![\w\-/'])", re.I)   # "No." and "Yes," count; "Not", "Nobody", "No-one", "Yes/no" do not


def verdict(answer):
    """'Yes' or 'No' when the expected answer opens with that word (spaces trimmed), otherwise None."""
    m = VERDICT.match((answer or "").strip())
    return m.group(1).capitalize() if m else None


def counts(questions, group):
    """{group name: {"n", "Yes", "No", "other"}} for the questions tagged confirmation; group(q) names a question's group."""
    out = {}
    for q in questions:
        if TAG in (q.get("tags") or []):
            c = out.setdefault(group(q), {"n": 0, "Yes": 0, "No": 0, "other": 0})
            c["n"] += 1
            c[verdict(q.get("expected_answer")) or "other"] += 1
    return out


def report_lines(c):
    """The REPORT.md lines for one group's counts: how many, how many Yes and No, and a warning when they are all the same."""
    if not c or not c["n"]:
        return []
    other = f", other {c['other']}" if c["other"] else ""
    line = f"Confirmation questions: {c['n']} (Yes {c['Yes']}, No {c['No']}{other})"
    if c["Yes"] == c["n"] or c["No"] == c["n"]:
        line += "; a model that always answers the same would score 100% on these; read their results with care"
    return [line + "."]
