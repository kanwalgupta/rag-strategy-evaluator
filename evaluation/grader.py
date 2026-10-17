# The grader: compares the positions of returned chunks with the positions of the marked answer (GRADING_RULES.md).
# It never reads words, only compares ranges. A span or chunk is a dict: {"doc": file name, "start": int, "end": int},
# start included, end not included, like Python slicing.


def covered_characters(gold, chunks):
    """How many characters of the gold span fall inside at least one of the chunks (GRADING_RULES section 4).

    - Only chunks from the same file as the gold span count.
    - A character covered by two chunks is counted once.
    Returns a whole number between 0 and gold["end"] - gold["start"].
    """
    raise NotImplementedError("Kanwal writes this")


def is_hit(gold, chunks):
    """True when at least half of the gold span is covered (exactly half counts). This is the main rule.

    Whole numbers only, no rounding: hit when 2 x covered_characters >= length of the span.
    """
    raise NotImplementedError("Kanwal writes this")


def is_found(row, chunks):
    """Was the QUESTION found? Combines its gold spans using the row's gold_mode (GRADING_RULES section 5).

    row = one test-set row (dict with "gold" and, when it has several spans, "gold_mode").
    - "any" (the default): found when at least one span is a hit -- several copies, one is enough (e.g. ec-018).
    - "all": found only when every span is a hit -- the answer needs passages from different places (e.g. ec-011).
    A row with no gold spans (unanswerable) is never "found"; those rows are not scored for search at all.
    """
    raise NotImplementedError("Kanwal writes this")


def is_fully_covered(gold, chunks):
    """True only when every character of the gold span is covered. Reported next to is_hit, not used to rank.

    Shows how often a "hit" holds only part of the answer: if half-covered and fully-covered counts are far apart,
    many hits are partial and some may miss the key words (e.g. holding "in France" of "a region in France").
    """
    raise NotImplementedError("Kanwal writes this")
