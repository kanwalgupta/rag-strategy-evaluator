# The trace of model calls (Kanwal, 2026-11-05): no API call, no cost.
import json
from concurrent.futures import ThreadPoolExecutor

import pytest

from evaluation.writer import trace


@pytest.fixture
def on(tmp_path):
    path = trace.start(tmp_path, "test")
    yield path
    trace.stop()


def lines(path):
    return [json.loads(x) for x in open(path, encoding="utf-8")] if path.exists() else []


def test_nothing_is_written_until_a_run_starts_the_trace(tmp_path):
    trace.stop()
    trace.record("model", prompt="x")
    assert not list(tmp_path.rglob("*.jsonl"))


def find_copies_like(pool):
    def judge(x):                       # the shape of the real checks: an inner function run in a thread pool
        trace.record("model", prompt=f"p{x}", reply={"yes": True})
        return x
    return list(pool.map(judge, [1, 2]))


def test_a_threaded_call_is_named_after_the_check_that_made_it(on):
    with ThreadPoolExecutor(2) as pool:
        find_copies_like(pool)
    got = lines(on)
    assert len(got) == 2 and {g["prompt"] for g in got} == {"p1", "p2"}
    assert all(g["check"].startswith("find_copies_like") for g in got) and got[0]["reply"] == {"yes": True}


def test_a_trace_never_breaks_a_run(on):
    trace.record("model", reply=object())          # not JSON: written as text, not raised
    assert "object" in lines(on)[0]["reply"]


def test_the_filter_prints_only_matching_lines(on, capsys, monkeypatch):
    trace.record("model", prompt="Where was Jane Holt born?")
    trace.record("model", prompt="Something else")
    monkeypatch.setattr("sys.argv", ["trace", str(on), "jane holt"])
    trace.main()
    assert capsys.readouterr().out.count("\n") == 1


def test_a_quote_the_file_does_not_hold_is_recorded_as_thrown_away(on):
    mark = pytest.importorskip("evaluation.writer.mark")
    sec = {"doc": "a.txt", "start": 0, "end": 20, "text": "Jane Holt was born."}
    assert mark.span_at(sec, "born in Paris", {"a.txt": "Jane Holt was born."}) is None
    got = lines(on)
    assert got[0]["event"] == "quote not in the file: thrown away" and got[0]["quote"] == "born in Paris"
