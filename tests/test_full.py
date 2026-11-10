# Full mode (python -m evaluation.run --config <file> --mode full; DECISIONS 2026-10-28 and 2026-11-09) end to end on a tiny
# documents folder, with fake replies only: the generator's client and the judge's ask are replaced, so no test reaches a
# provider and nothing is paid. The search step is the real one (local, free).
import json
from types import SimpleNamespace as NS

import pytest

import evaluation.run as run
import test_run_config as rc                          # the tiny documents and questions (a module: its tests aren't re-collected)
from evaluation import answer_scores as scores
from evaluation import answers, full
from evaluation.judge import AccountError, Correct, Faithful

N = 8 * 9                                             # 7 answerable + 1 unanswerable question, x 9 compared setups


class FakeClient:
    """Stands in for the OpenAI client: counts calls, keeps what was sent, and after `refuse_after` calls answers like an
    account with no credit."""
    def __init__(self, refuse_after=None):
        self.sent, self.refuse_after = [], refuse_after
        self.chat = NS(completions=NS(create=self.create))

    async def create(self, **kw):
        if self.refuse_after is not None and len(self.sent) >= self.refuse_after:
            self.sent.append(kw)
            raise RuntimeError("Error code: 429 - {'error': {'code': 'insufficient_quota'}}")
        self.sent.append(kw)
        return NS(choices=[NS(message=NS(content="An answer [1]."), finish_reason="stop")],
                  usage=NS(prompt_tokens=1000, completion_tokens=100))


def fake_judge(refuse_after=None):
    """Stands in for the judge: counts calls, keeps (model, system prompt), and after `refuse_after` calls answers like an
    empty prepaid balance."""
    calls = []

    def ask(model, system, user, schema):
        if refuse_after is not None and len(calls) >= refuse_after:
            raise AccountError("HTTP 429: monthly spending cap")
        calls.append((model, system))
        return Faithful(claims=[]) if schema is Faithful else Correct(points=[], reasoning="r", verdict="correct")
    return ask, calls


def setup(tmp_path, monkeypatch, budget, client=None, judge=None, extra=""):
    """The tiny folder, a config with its own generator prompt, judge model and audience, and the fakes wired in."""
    (tmp_path / "my_answer_prompt.txt").write_text("MY ANSWER RULES", encoding="utf-8")
    config = ('[corpus]\nname = "tiny"\ndocuments = "docs"\nquestions = "questions.jsonl"\n'
              '[report]\nresults_folder = "out"\n'
              '[generator]\nprompt = "my_answer_prompt.txt"\n'
              '[judge]\nmodel = "claude-sonnet-5-5"\naudience = "a home gardener"\n'
              f'[spending]\nbudget_usd = {budget}\n' + extra)
    path = rc.make(tmp_path, config=config)
    client = client or FakeClient()
    monkeypatch.setattr(full, "make_client", lambda: client)
    ask, calls = judge or fake_judge()
    monkeypatch.setattr(scores, "make_ask", lambda spend: ask)
    monkeypatch.setattr(scores, "AT_ONCE", 1)                             # one answer at a time: fixed stop points
    monkeypatch.setattr(answers, "AT_ONCE", 1)
    return path, client, calls


def expected_estimate():
    """By hand: 72 answers to write; 72 to judge once plus round(10% of 72) = 7 repeat-check answers."""
    return 72 * answers.COST_PER_ANSWER + (72 + 7) * scores.COST_PER_ANSWER


@pytest.mark.parametrize("budget", [0, 1.0])
def test_full_mode_prints_the_estimate_and_refuses_when_the_budget_does_not_cover_it(tmp_path, monkeypatch, capsys, budget):
    path, client, calls = setup(tmp_path, monkeypatch, budget)
    with pytest.raises(SystemExit) as stop:
        run.main(["--config", str(path), "--mode", "full"])
    msg = str(stop.value)
    assert msg.startswith("Full mode refused") and f"${expected_estimate():.2f}" in msg and "Nothing was run" in msg
    assert ("0 means no paid step may run" in msg) == (budget == 0) and "--mode fast" in msg
    printed = capsys.readouterr().out
    assert "Full mode estimate: 72 of 72 answers to write" in printed and "72 answers to judge x 1 + about 7 repeat-check" \
        in printed and f"In all about ${expected_estimate():.2f}" in printed
    assert "measured with gemini-4-argon, so for claude-sonnet-5-5 a rough guide" in printed
    assert not (tmp_path / "out").exists() and client.sent == [] and calls == []   # nothing ran, not even the search


def test_full_mode_runs_search_answers_and_judge_into_one_folder_and_one_report(tmp_path, monkeypatch, capsys):
    path, client, calls = setup(tmp_path, monkeypatch, 5)
    out = run.main(["--config", str(path), "--mode", "full"])
    # search: the usual files and the winner
    for name in ("per_question.csv", "recommendation.csv", "settings.json", "winning_config.toml"):
        assert (out / name).exists()
    # answers: every question x setup, with the config's generator model and prompt file
    rows = full.read_answers(out)
    assert len(rows) == N and len(client.sent) == N and all(r["answer"] == "An answer [1]." for r in rows)
    assert {(r["chunking"], r["method"]) for r in rows} == set(answers.setups())
    assert all(kw["model"] == "gpt-4o-mini-2024-07-18" and kw["messages"][0]["content"] == "MY ANSWER RULES"
               for kw in client.sent)
    assert {r["prompt"] for r in rows} == {"my_answer_prompt.txt"}
    assert sum(r["answerable"] for r in rows) == 63 and all(r["found"] is None for r in rows if not r["answerable"])
    # judge: every answer once, the repeat check on 7, the config's judge model, prompts and audience
    assert len(scores.saved(out / "verdicts.jsonl")) == N and len(scores.saved(out / "repeat_verdicts.jsonl")) == 7
    assert len(calls) == 2 * (N + 7) and {m for m, _ in calls} == {"claude-sonnet-5-5"}
    assert all("a home gardener" in system for _, system in calls)
    # one report: the search part, then the answers part
    report = (out / "REPORT.md").read_text(encoding="utf-8")
    assert report.index("# Retrieval results") < report.index("## Winning configuration") < report.index(full.MARK) \
        < report.index("# Full mode: answers and the judge") < report.index("# Answer scores per setup")
    assert "judge `claude-sonnet-5-5`, one judgment per answer, plus the repeat check" in report
    assert "7 answers judged a second time" in report and "Stopped" not in report
    assert "| size-500 + BM25 | 8 | 8 | 100% |" in report
    started = json.loads((out / full.RUN_FILE).read_text(encoding="utf-8"))
    assert started["judge"]["model"] == "claude-sonnet-5-5" and len(started["runs"]) == 1
    assert started["runs"][0]["answers_usd"] == round(N * answers.cost(1000, 100), 4)      # saved to 4 decimals
    assert "this run spent $" in capsys.readouterr().out


def test_a_judge_refusal_keeps_every_verdict_and_a_resume_pays_only_for_the_rest(tmp_path, monkeypatch):
    path, client, calls = setup(tmp_path, monkeypatch, 5, judge=fake_judge(refuse_after=20))   # 10 answers, then no credit
    with pytest.raises(SystemExit, match="STOPPED: the provider refused the account: HTTP 429: monthly spending cap"):
        run.main(["--config", str(path), "--mode", "full"])
    out, = (tmp_path / "out").iterdir()
    assert len(scores.saved(out / "verdicts.jsonl")) == 10 and len(full.read_answers(out)) == N
    report = (out / "REPORT.md").read_text(encoding="utf-8")
    assert "## Stopped early" in report and "spending cap" in report and "--mode full --resume" in report
    assert report.count(full.MARK) == 1 and "# Retrieval results" in report

    client2, judge2 = FakeClient(), fake_judge()
    monkeypatch.setattr(full, "make_client", lambda: client2)
    monkeypatch.setattr(scores, "make_ask", lambda spend: judge2[0])
    again = run.main(["--config", str(path), "--mode", "full", "--resume", str(out)])
    assert again == out and client2.sent == []                       # every answer was already written: none asked again
    assert len(judge2[1]) == 2 * ((N - 10) + 7)                     # only the 62 missing answers, then the repeat check
    assert len(scores.saved(out / "verdicts.jsonl")) == N
    report = (out / "REPORT.md").read_text(encoding="utf-8")
    assert "Stopped" not in report and report.count(full.MARK) == 1 and report.count("# Retrieval results") == 1
    assert len(json.loads((out / full.RUN_FILE).read_text(encoding="utf-8"))["runs"]) == 2


def test_a_generator_refusal_stops_before_the_judge_and_a_resume_asks_only_the_unwritten_answers(tmp_path, monkeypatch,
                                                                                                    capsys):
    path, client, calls = setup(tmp_path, monkeypatch, 5, client=FakeClient(refuse_after=10))
    with pytest.raises(SystemExit, match="STOPPED.*insufficient_quota"):
        run.main(["--config", str(path), "--mode", "full"])
    out, = (tmp_path / "out").iterdir()
    rows = full.read_answers(out)
    assert len(client.sent) == 11 and sum(r["answer"] is not None for r in rows) == 10   # no call after the refusal
    assert calls == [] and not (out / "verdicts.jsonl").exists()                         # nothing judged
    assert "The generator's provider refused the account" in (out / "REPORT.md").read_text(encoding="utf-8")
    capsys.readouterr()

    client2 = FakeClient()
    monkeypatch.setattr(full, "make_client", lambda: client2)
    run.main(["--config", str(path), "--mode", "full", "--resume", str(out)])
    assert "Full mode estimate: 62 of 72 answers to write" in capsys.readouterr().out
    assert len(client2.sent) == N - 10 and all(r["answer"] for r in full.read_answers(out))
    assert [(r["id"], r["chunking"], r["method"]) for r in full.read_answers(out)] == \
        [(r["id"], r["chunking"], r["method"]) for r in rows]                              # same order: items stay the same
    assert len(scores.saved(out / "verdicts.jsonl")) == N


def test_a_crash_in_the_judge_step_leaves_a_folder_that_resumes(tmp_path, monkeypatch):
    """Not an account refusal but a crash (an error the judge does not catch, or the process stopped): the answers and the
    verdicts paid for are on disk, so --resume must accept the folder and pay only for the rest."""
    def crashing(model, system, user, schema):
        if len(calls) >= 20:
            raise RuntimeError("HTTP 400: bad request")
        calls.append(model)
        return Faithful(claims=[]) if schema is Faithful else Correct(points=[], reasoning="r", verdict="correct")
    calls = []
    path, client, _ = setup(tmp_path, monkeypatch, 5, judge=(crashing, calls))
    with pytest.raises(RuntimeError, match="HTTP 400"):
        run.main(["--config", str(path), "--mode", "full"])
    out, = (tmp_path / "out").iterdir()
    assert len(scores.saved(out / "verdicts.jsonl")) == 10 and len(full.read_answers(out)) == N
    client2, judge2 = FakeClient(), fake_judge()
    monkeypatch.setattr(full, "make_client", lambda: client2)
    monkeypatch.setattr(scores, "make_ask", lambda spend: judge2[0])
    assert run.main(["--config", str(path), "--mode", "full", "--resume", str(out)]) == out
    assert client2.sent == [] and len(judge2[1]) == 2 * ((N - 10) + 7)
    assert len(json.loads((out / full.RUN_FILE).read_text(encoding="utf-8"))["runs"]) == 1


def test_three_judge_runs_from_the_config_take_the_majority_and_skip_the_repeat_check(tmp_path, monkeypatch, capsys):
    path, client, calls = setup(tmp_path, monkeypatch, 10, extra="")
    text = path.read_text(encoding="utf-8").replace('audience = "a home gardener"\n', 'audience = "a home gardener"\nruns = 3\n')
    path.write_text(text, encoding="utf-8")
    out = run.main(["--config", str(path), "--mode", "full"])
    assert "72 answers to judge x 3 + about 0 repeat-check" in capsys.readouterr().out
    assert len(calls) == 2 * 3 * N and not (out / "repeat_verdicts.jsonl").exists()
    assert all(len(v["runs"]) == 3 for v in scores.saved(out / "verdicts.jsonl", 3).values())
    assert "3 judgments per answer, the majority counts" in (out / "REPORT.md").read_text(encoding="utf-8")


def test_the_estimate_by_hand():
    judge = {"repeat_share": 0.1, "runs": 1}
    est = full.estimate(100, 40, {i: {} for i in range(1, 31)}, {}, judge, 2000)
    # 40 answers to write; 70 of 100 still to judge, and 10 repeat-check answers (10% of 100)
    assert (est["to_write"], est["to_judge"], est["repeats"]) == (40, 70, 10)
    assert est["total"] == pytest.approx(40 * answers.COST_PER_ANSWER + 80 * scores.COST_PER_ANSWER)
    three = full.estimate(100, 0, {}, {}, {"repeat_share": 0.1, "runs": 3}, 2000)
    assert three["repeats"] == 0 and three["total"] == pytest.approx(300 * scores.COST_PER_ANSWER)
    assert full.estimate(100, 0, {}, {}, {"repeat_share": 0.1, "runs": 3}, 4000)["total"] == pytest.approx(2 * three["total"])
    assert full.estimate(100, 0, {}, {}, {"repeat_share": 0.1, "runs": 3}, 500)["total"] == pytest.approx(three["total"])
    assert answers.COST_PER_ANSWER * 675 == pytest.approx(0.2803)               # the measured answer run, 2026-11-07


def test_the_budget_gate():
    est = {"total": 2.0}
    assert full.refusal(est, 2.0) is None and full.refusal(est, 2.5) is None
    assert "more than spending.budget_usd = $1.99" in full.refusal(est, 1.99)
    assert "0 means no paid step" in full.refusal(est, 0)
    assert full.refusal({"total": 0.0}, 0) is None                             # nothing left to pay for


def test_a_model_without_a_known_price_is_refused_before_anything_runs(tmp_path, monkeypatch):
    path, client, calls = setup(tmp_path, monkeypatch, 50)
    path.write_text(path.read_text(encoding="utf-8").replace("[generator]\n", '[generator]\nmodel = "gpt-9"\n'),
                    encoding="utf-8")
    with pytest.raises(SystemExit, match='generator.model = "gpt-9" has no known price'):
        run.main(["--config", str(path), "--mode", "full"])
    assert not (tmp_path / "out").exists()


def test_fast_mode_is_the_default_and_makes_no_paid_step(tmp_path, monkeypatch):
    path, client, calls = setup(tmp_path, monkeypatch, 50)
    out = run.main(["--config", str(path)])
    assert not (out / "answers.jsonl").exists() and client.sent == [] and calls == []
    assert full.MARK not in (out / "REPORT.md").read_text(encoding="utf-8")


def test_full_mode_and_resume_need_their_partners(tmp_path, capsys):
    with pytest.raises(SystemExit):
        run.main(["--mode", "full"])
    assert "--mode full needs --config" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        run.main(["--config", "x.toml", "--resume", "somewhere"])
    assert "use it with --mode full" in capsys.readouterr().err


def test_resume_refuses_a_folder_started_with_other_questions_before_anything_runs(tmp_path, monkeypatch):
    path, client, calls = setup(tmp_path, monkeypatch, 5)
    folder = tmp_path / "earlier"
    folder.mkdir()
    (folder / full.RUN_FILE).write_text(json.dumps({"generator": {"model": "gpt-4o-mini-2024-07-18"}, "judge": {},
                                                    "setups": [], "questions": ["other"], "runs": []}), encoding="utf-8")
    with pytest.raises(SystemExit, match="The questions differ"):
        run.main(["--config", str(path), "--mode", "full", "--resume", str(folder)])
    assert client.sent == [] and calls == [] and not (tmp_path / "out").exists()


def test_answers_that_do_not_match_the_runs_questions_and_setups_are_refused_before_any_call(tmp_path, monkeypatch):
    path, client, calls = setup(tmp_path, monkeypatch, 5)
    plan = run.config_plan(path)
    questions = plan["corpora"]["tiny"]["questions"]
    old = [{"id": "zz", "chunking": "size-500", "method": "BM25", "answer": None}]
    with pytest.raises(SystemExit, match="does not match this run's questions and setups"):
        full.write_answers(tmp_path, plan, questions, [("size-500", "BM25")], {"model": "m", "prompt": "p"}, old, 5)
    assert client.sent == []


def test_resume_refuses_a_folder_that_is_not_a_full_run(tmp_path, monkeypatch):
    path, client, calls = setup(tmp_path, monkeypatch, 5)
    (tmp_path / "elsewhere").mkdir()
    with pytest.raises(SystemExit, match="not a full-mode results folder"):
        run.main(["--config", str(path), "--mode", "full", "--resume", str(tmp_path / "elsewhere")])
