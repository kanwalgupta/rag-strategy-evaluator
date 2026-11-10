# The judge with fake replies: no model is called, nothing is paid. Every number here is checked by hand.
import json

import pytest

from evaluation import judge
from evaluation.judge import Claim, Correct, Faithful, Point

PASSAGES = [{"doc": "a.md", "start": 0, "end": 60, "text": "Use   `Depends` to declare\na dependency. It runs per request."}]


def claim(verdict="SUPPORTED", quote="Use `Depends` to declare a dependency", about=False):
    return Claim(claim="c", about_passages=about, reasoning="r", quote=quote, verdict=verdict)


def test_a_quote_counts_with_any_spacing_but_not_when_absent():
    assert judge.quote_found("Use `Depends` to declare a dependency", PASSAGES)
    assert not judge.quote_found("Use Depends everywhere", PASSAGES)
    assert not judge.quote_found("   ", PASSAGES)


def test_faithful_needs_every_claim_supported_with_its_quote_in_a_passage():
    assert judge.is_faithful(Faithful(claims=[claim()]), PASSAGES)
    assert not judge.is_faithful(Faithful(claims=[claim(), claim("NOT GIVEN", "")]), PASSAGES)
    assert not judge.is_faithful(Faithful(claims=[claim("CONTRADICTED")]), PASSAGES)
    assert not judge.is_faithful(Faithful(claims=[claim(quote="words the passage never says")]), PASSAGES)   # no quote, NOT GIVEN


def test_a_claim_about_what_the_passages_leave_out_needs_no_quote_and_no_claims_is_faithful():
    assert judge.is_faithful(Faithful(claims=[claim(quote="", about=True)]), PASSAGES)
    assert judge.is_faithful(Faithful(claims=[]), PASSAGES)


def test_majority_and_a_three_way_split_takes_partly():
    assert judge.majority_faithful(["no", "yes", "no"]) == "no"
    assert judge.majority_grade(["correct", "wrong", "correct"]) == "correct"
    assert judge.majority_grade(["correct", "wrong", "partly"]) == "partly"
    assert judge.majority_grade(["correct", "wrong"]) == "partly"
    assert judge.majority_grade(["correct", "partly"]) == "partly"
    assert judge.majority_grade(["wrong", "partly"]) == "wrong"
    assert judge.majority_grade([]) is None


def test_kappa_by_hand():
    # 10 pairs: 8 agree; human yes 6 / no 4, judge yes 6 / no 4 -> chance = (36 + 16) / 100 = 0.52; (0.8 - 0.52) / 0.48
    pairs = [("yes", "yes")] * 5 + [("no", "no")] * 3 + [("yes", "no"), ("no", "yes")]
    assert judge.kappa(pairs) == pytest.approx(0.28 / 0.48)
    assert judge.kappa([("yes", "yes")] * 3) is None              # everyone says yes: chance agreement is 1, kappa undefined
    assert judge.kappa([]) is None


def test_scores_recall_on_unfaithful_and_groups():
    rows = [{"item": i, "trap": i <= 3} for i in (1, 2, 3, 4, 5)]
    labels = {1: ("no", "wrong"), 2: ("no", "partly"), 3: ("no", "wrong"), 4: ("yes", "correct"), 5: ("yes", "correct")}
    judged = {1: {"faithful": "no", "correct": "wrong"}, 2: {"faithful": "yes", "correct": "partly"},
              3: {"faithful": "no", "correct": "partly"}, 4: {"faithful": "no", "correct": "correct"},
              5: {"faithful": "yes", "correct": "correct"}}
    every, trap, other = judge.scores(judged, labels, rows)
    # unfaithful by hand: 1, 2, 3; the judge flags 1 and 3 -> recall 2/3; faithful agreement 1, 3, 5 of 5
    assert (every["n"], every["faithful_agreement"], every["unfaithful_by_hand"]) == (5, 0.6, 3)
    assert every["recall_on_unfaithful"] == pytest.approx(2 / 3)
    assert every["correct_agreement"] == 0.8
    assert (trap["n"], trap["recall_on_unfaithful"]) == (3, pytest.approx(2 / 3))
    assert (other["n"], other["recall_on_unfaithful"], other["faithful_agreement"]) == (2, None, 0.5)


def test_label_sets_first_last_never_changed_and_item_3_left_out(tmp_path):
    lines = [{"item": 1, "faithful": "no", "correct": "wrong"}, {"item": 2, "faithful": "yes", "correct": "correct"},
             {"item": 3, "faithful": "yes", "correct": "partly"}, {"item": 1, "faithful": "yes", "correct": "partly"},
             {"item": 2, "faithful": "yes", "correct": "correct"}]
    path = tmp_path / "labels.jsonl"
    path.write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8")
    sets = judge.label_sets(path)
    assert sets["final"] == {1: ("yes", "partly"), 2: ("yes", "correct"), 3: ("yes", "partly")}
    assert sets["independent"] == {1: ("no", "wrong"), 2: ("yes", "correct")}
    assert sets["never changed"] == {2: ("yes", "correct")}        # saving the same label again is not a change


def test_judge_row_asks_both_questions_each_run_and_keeps_the_majority():
    row = {"item": 7, "id": "fa-001", "question": "How?", "answer": "Use Depends [1].", "expected_answer": "Use Depends.",
           "passages": PASSAGES}
    replies = iter([Faithful(claims=[claim()]), Correct(points=[], reasoning="r", verdict="correct"),
                    Faithful(claims=[claim("NOT GIVEN", "")]), Correct(points=[], reasoning="r", verdict="partly"),
                    Faithful(claims=[claim()]), Correct(points=[Point(point="p", in_answer="yes", in_passages=True, needed=True)],
                                                       reasoning="r", verdict="correct")])
    asked = []

    def ask(model, system, user, schema):
        asked.append(schema)
        assert "a developer who reads code" in system and "Use Depends [1]." in user and "(document: a.md)" in user
        return next(replies)
    v = judge.judge_row(ask, "m", row, "a developer who reads code", repeats=3)
    assert asked == [Faithful, Correct] * 3
    assert (v["faithful"], v["correct"], v["same_every_run"]) == ("yes", "correct", False)
    assert [r["faithful"] for r in v["runs"]] == ["yes", "no", "yes"]


def test_reused_faithful_verdicts_are_kept_and_only_correct_is_asked():
    row = {"item": 7, "id": "x", "question": "q", "answer": "a", "expected_answer": "k", "passages": PASSAGES}
    earlier = {"runs": [{"faithful": f, "claims": [], "quotes_missing": 0} for f in ("no", "no", "yes")]}
    asked = []

    def ask(model, system, user, schema):
        asked.append(schema)
        return Correct(points=[], reasoning="r", verdict="wrong")
    v = judge.judge_row(ask, "m", row, "x", repeats=3, reuse=earlier)
    assert asked == [Correct] * 3
    assert (v["faithful"], v["correct"]) == ("no", "wrong") and [r["faithful"] for r in v["runs"]] == ["no", "no", "yes"]


def test_the_correct_prompt_has_both_labeling_page_rules():
    c = judge.CORRECT_PROMPT.read_text(encoding="utf-8")
    assert judge.CORRECT_PROMPT.name == "judge_correct_v2.txt"
    assert "says the passages don't answer it: wrong" in c and "right with a wrong extra claim" in c


def test_a_failed_reply_is_kept_as_missing_not_as_a_verdict():
    row = {"item": 7, "id": "x", "question": "q", "answer": "a", "expected_answer": "k", "passages": PASSAGES}
    v = judge.judge_row(lambda *a: None, "m", row, "x", repeats=2)
    assert (v["faithful"], v["correct"], v["same_every_run"]) == (None, None, False)


def test_a_dropped_gemini_connection_is_retried_not_fatal(monkeypatch):
    import http.client
    import io
    import urllib.request
    pytest.importorskip("anthropic")
    monkeypatch.setenv("GEMINI_API_KEY", "fake")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake")
    monkeypatch.setattr(judge.time, "sleep", lambda s: None)
    reply = {"candidates": [{"content": {"parts": [{"text": Correct(points=[], reasoning="r", verdict="partly").model_dump_json()}]}}],
             "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 5}}
    calls = []

    def urlopen(req, timeout):
        calls.append(1)
        if len(calls) == 1:                       # what Google did on 2026-11-09
            raise http.client.RemoteDisconnected("Remote end closed connection without response")
        return io.BytesIO(json.dumps(reply).encode())
    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    ask = judge.make_ask(judge.Spend())
    assert ask("gemini-4-argon", "s", "u", Correct).verdict == "partly" and len(calls) == 2


def test_an_empty_account_stops_at_once_but_a_busy_spell_is_retried(monkeypatch):
    import io
    import urllib.error
    import urllib.request
    pytest.importorskip("anthropic")
    monkeypatch.setenv("GEMINI_API_KEY", "fake")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake")
    monkeypatch.setattr(judge.time, "sleep", lambda s: None)
    calls = []

    def refuse(message):
        def urlopen(req, timeout):
            calls.append(1)
            body = json.dumps({"error": {"code": 429, "message": message, "status": "RESOURCE_EXHAUSTED"}}).encode()
            raise urllib.error.HTTPError(req.full_url, 429, "Too Many Requests", {}, io.BytesIO(body))
        return urlopen
    # what Google answered on 2026-11-09 when the prepaid credit ran out: no retries, the run is told to stop
    monkeypatch.setattr(urllib.request, "urlopen", refuse("Your project has exceeded its monthly spending cap. Please go to AI Studio"))
    ask = judge.make_ask(judge.Spend())
    with pytest.raises(judge.AccountError, match="spending cap"):
        ask("gemini-4-argon", "s", "u", Correct)
    assert len(calls) == 1
    calls.clear()                                 # an ordinary rate limit is a busy spell: retried, then a missing verdict
    monkeypatch.setattr(urllib.request, "urlopen", refuse("Resource has been exhausted (e.g. check quota)."))
    assert ask("gemini-4-argon", "s", "u", Correct) is None and len(calls) == judge.TRIES


def test_no_wait_after_the_last_try(monkeypatch):
    """A busy spell is waited out between tries; after the last try the verdict is missing at once (the last wait was 32
    seconds per call for nothing)."""
    import io
    import urllib.error
    import urllib.request
    pytest.importorskip("anthropic")
    monkeypatch.setenv("GEMINI_API_KEY", "fake")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake")
    waits = []
    monkeypatch.setattr(judge.time, "sleep", waits.append)

    def urlopen(req, timeout):
        raise urllib.error.HTTPError(req.full_url, 503, "busy", {}, io.BytesIO(b"high demand"))
    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    assert judge.make_ask(judge.Spend())("gemini-4-argon", "s", "u", Correct) is None
    assert waits == [1, 2, 4, 8, 16]                      # between the 6 tries, none after the last


def test_a_bad_gemini_key_stops_the_run_like_an_empty_account(monkeypatch):
    """Google answers a key it doesn't accept with HTTP 400 INVALID_ARGUMENT, reason API_KEY_INVALID, not 401 / 403. Every
    later call fails the same way, so it is an account refusal (the run stops with its reason), not a crash."""
    import io
    import urllib.error
    import urllib.request
    pytest.importorskip("anthropic")
    monkeypatch.setenv("GEMINI_API_KEY", "fake")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake")
    monkeypatch.setattr(judge.time, "sleep", lambda s: None)
    body = json.dumps({"error": {"code": 400, "message": "API key not valid. Please pass a valid API key.",
                                 "status": "INVALID_ARGUMENT", "details": [{"reason": "API_KEY_INVALID"}]}}).encode()

    def urlopen(req, timeout):
        raise urllib.error.HTTPError(req.full_url, 400, "Bad Request", {}, io.BytesIO(body))
    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    with pytest.raises(judge.AccountError, match="API key not valid"):
        judge.make_ask(judge.Spend())("gemini-4-argon", "s", "u", Correct)


def test_the_prompts_carry_the_rubric_rules():
    f, c = judge.FAITHFUL_PROMPT.read_text(encoding="utf-8"), judge.CORRECT_PROMPT.read_text(encoding="utf-8")
    assert "Every passage shown counts" in f and "Combining two or more passages counts" in f and "wrong assumption" in f
    assert "side remark is still correct" in c and "never turns an answer that misses the main point" in c and "wrong assumption" in c


def test_schema_references_are_written_in_place():
    s = judge.resolve_refs(Faithful.model_json_schema())
    assert "$defs" not in json.dumps(s) and "$ref" not in json.dumps(s)
    assert s["properties"]["claims"]["items"]["properties"]["verdict"]["enum"] == ["SUPPORTED", "NOT GIVEN", "CONTRADICTED"]


def test_the_real_sample_and_labels_load():
    rows = judge.load_sample()
    assert len(rows) == 60 and sorted(r["item"] for r in rows) == list(range(1, 61))
    assert all(isinstance(r["passages"], list) for r in rows)
    sets = judge.label_sets()
    assert len(sets["final"]) == 60 and 3 not in sets["independent"]
    fin = list(sets["final"].values())
    assert sum(f == "no" for f, _ in fin) == 16 and Counter_of(c for _, c in fin) == {"correct": 32, "partly": 16, "wrong": 12}


def Counter_of(xs):
    from collections import Counter
    return dict(Counter(xs))
