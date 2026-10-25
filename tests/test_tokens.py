# Tests for the generator-token counter used by the text budget.
import pytest

from evaluation.tokens import GeneratorTokens


@pytest.fixture(scope="module")
def gen():
    return GeneratorTokens()


def test_counts_with_gpt_4o_mini_tokenizer(gen):
    assert gen.name == "gpt-4o-mini (o200k_base)"
    assert gen.count("You can declare optional query parameters, by setting their default to None.") == 14


@pytest.mark.parametrize("text", [
    "You can declare optional query parameters, by setting their default to None.",
    "Montréal, Zürich and São Paulo. Emoji 🙂 and 北京 too.",
    "Waiting 🕙 again, then ⏸🔀⏯ code. 🚨 Keep in mind.",               # emoji of 2-3 tokens each (FastAPI pages)
    "```python\nasync def read_item(q: str | None = None):\n    return q\n```",
])
def test_keep_end_is_always_an_exact_prefix_of_whole_tokens(gen, text):
    total = gen.count(text)
    for n in range(total + 1):
        end = gen.keep_end(text, n)
        assert 0 <= end <= len(text)
        assert gen.count(text[:end]) <= n                                 # never more than n tokens kept
    assert gen.keep_end(text, total) == len(text)                         # all tokens = the whole text


def test_keep_end_grows_with_n(gen):
    text = "one two three four five six"
    ends = [gen.keep_end(text, n) for n in range(gen.count(text) + 1)]
    assert ends == sorted(ends)
