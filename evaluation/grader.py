# The grader: compares the positions of returned chunks with the positions of the marked answer (GRADING_RULES.md).
# It never reads words, only compares ranges. A span or chunk is a dict: {"doc": file name, "start": int, "end": int},
# start included, end not included, like Python slicing.


def covered_characters(gold, chunks):
    """How many characters of the gold span fall inside at least one of the chunks (GRADING_RULES section 4).

    - Only chunks from the same file as the gold span count.
    - A character covered by two chunks is counted once.
    Returns a whole number between 0 and gold["end"] - gold["start"].
    An empty or backwards answer key (end <= start) is an error, not a hit: 2 x 0 >= 0 would otherwise
    count it as found even when search returned nothing.
    """
    if gold["end"] <= gold["start"]:
        raise ValueError(f"answer key has no letters: {gold}")
    covered = set()                                  # character positions of the answer that some chunk holds
    for c in chunks:
        if c["end"] <= c["start"]:                    # a chunk with no letters means a chunker bug: fail loudly
            raise ValueError(f"chunk has no letters (end <= start): {c}")
        if c["doc"] != gold["doc"]:                  # a chunk from another file covers nothing
            continue
        start = max(c["start"], gold["start"])        # overlap begins at the later of the two starts
        end = min(c["end"], gold["end"])              # ...and stops at the earlier of the two ends
        covered.update(range(start, end))             # empty if they don't overlap; a set keeps each position once
    return len(covered)


def is_hit(gold, chunks):
    """True when at least half of the gold span is covered (exactly half counts). This is the main rule.

    Whole numbers only, no rounding: hit when 2 x covered_characters >= length of the span.
    """
    length = gold["end"] - gold["start"]
    return 2 * covered_characters(gold, chunks) >= length


def is_found(row, chunks, span_test=None):
    """Was the QUESTION found? Combines its gold spans using the row's gold_mode (GRADING_RULES section 5).

    row = one test-set row (dict with "gold" and, when it has several spans, "gold_mode").
    - "any" (the default): found when at least one span is a hit -- several copies, one is enough (e.g. ec-018).
    - "all": found only when every needed piece is a hit -- the answer needs passages from different places (e.g.
      ec-011). In an "all" row, spans may carry a "piece" number: spans with the same number are copies of one
      piece, and any one copy is enough for that piece (AND across pieces, OR across copies; DECISIONS 2026-10-24).
      A span without a number is its own piece, so older rows work unchanged.
    Capitals are ignored ("All" = "all"); any other word is an error, never a quiet fallback to "any".
    A row with no gold spans (unanswerable) is never "found"; those rows are not scored for search at all.
    span_test = how one span is judged: is_hit (the default, the main rule) or is_fully_covered (the strict column,
    GRADING_RULES section 6: same any/all logic, but a span counts only when every character is covered).
    """
    pieces = row["gold"]
    if len(pieces) == 0:                              # unanswerable: never found (trap: "all" of nothing would be True)
        return False
    mode = row.get("gold_mode", "any").lower()        # missing mode = "any"; capitals ignored
    if mode not in ("any", "all"):
        raise ValueError(f"unknown gold_mode {row.get('gold_mode')!r}: must be 'any' or 'all'")
    span_test = span_test or is_hit
    if mode == "any":
        return any(span_test(span, chunks) for span in pieces)          # OR: at least one copy is a hit
    return all(any(span_test(copy, chunks) for copy in copies)           # AND across pieces,
               for copies in _piece_groups(row).values())               # OR across the copies of each piece


def _piece_groups(row):
    """An "all" row's spans grouped by piece: spans with the same "piece" number are copies; a span without one is
    its own piece."""
    groups = {}
    for i, span in enumerate(row["gold"]):
        groups.setdefault(span.get("piece", f"own-{i}"), []).append(span)
    return groups


def share_found(row, chunks, span_test=None):
    """The share of needed pieces that are hit (GRADING_RULES section 5): for an "all" row, pieces with at least one
    copy hit / all pieces, e.g. 6 of 8 list items = 0.75 ("incomplete but not wrong"; Kanwal, 2026-10-07: 2 of 3
    pieces is a better near-miss than 0 of 3). For an "any" row there is one piece, so it is 1.0 or 0.0."""
    if len(row["gold"]) == 0:
        return 0.0
    span_test = span_test or is_hit
    if row.get("gold_mode", "any").lower() != "all":
        return 1.0 if is_found(row, chunks, span_test) else 0.0
    groups = _piece_groups(row).values()
    return sum(any(span_test(copy, chunks) for copy in copies) for copies in groups) / len(groups)


def _must_be_answerable(row):
    """Safety net: unanswerable questions (no answer location) are not scored for search (GRADING_RULES section 1).
    The run command skips them before grading; if one gets here, that skip is missing, and a quiet 0 would
    lower every score. So stop with an error instead.
    """
    if len(row["gold"]) == 0:
        raise ValueError(f"question {row.get('id', '?')} has no answer location; it must be skipped, not scored")


def found_at_k(row, ranked_chunks, k, span_test=None):
    """Was the question found using only the top k chunks of the search's ranked list? (GRADING_RULES section 6)
    ranked_chunks = the search's list, best first. Chunks after position k are ignored.
    """
    _must_be_answerable(row)
    return is_found(row, ranked_chunks[:k], span_test)


def share_at_k(row, ranked_chunks, k, span_test=None):
    """share_found using only the top k chunks."""
    _must_be_answerable(row)
    return share_found(row, ranked_chunks[:k], span_test)


def reciprocal_rank(row, ranked_chunks, max_k=10):
    """1 / (smallest k at which the question is found), looking at most at the top max_k chunks; 0 if not found.
    Found at 1 -> 1.0, at 2 -> 0.5, at 3 -> 0.333..., not within 10 -> 0. MRR = the average of this over questions.
    The top k chunks are judged TOGETHER, so an answer split over ranks 2 and 5 is found at 5, and an "all" row is
    found at the rank where its last needed piece arrives.
    """
    _must_be_answerable(row)
    for k in range(1, max_k + 1):                     # k = 1, 2, ..., 10
        if found_at_k(row, ranked_chunks, k):
            return 1 / k
    return 0.0


def is_touched(gold, chunks):
    """True when at least one character of the gold span is covered (GRADING_RULES section 6). Reported, not ranked."""
    return covered_characters(gold, chunks) > 0


def within_budget(ranked_chunks, budget, count, keep_end, list_length=50):
    """The chunks the generator would read with a budget of `budget` tokens (GRADING_RULES section 6, text budget).

    Goes down the list (at most `list_length` chunks), adding each chunk's own token count; the chunk that crosses the
    limit is cut after its last whole token that still fits. count(text) gives a text's token count; keep_end(text, n)
    gives the character where its first n whole tokens end (from the tokenizer's offsets, an exact prefix).
    Repeated text counts every time it is sent.
    """
    taken, left = [], budget
    for c in ranked_chunks[:list_length]:
        n = count(c["text"])
        if n <= left:
            taken.append(c)
            left -= n
        else:
            end = c["start"] + keep_end(c["text"], left)
            if end > c["start"]:
                taken.append({**c, "end": end, "text": c["text"][:end - c["start"]]})
            break
        if left == 0:
            break
    return taken


def found_within_budget(row, ranked_chunks, budget, count, keep_end, span_test=None):
    """Is the question found using only the text that fits in the budget? (GRADING_RULES section 6)"""
    _must_be_answerable(row)
    return is_found(row, within_budget(ranked_chunks, budget, count, keep_end), span_test)


TEXT_TYPES = {"paragraph": "text", "heading": "text"}


def answer_location(row, elements_by_doc):
    """Where the answer sits: the type of document element holding most of each gold span ("text", "code", "list",
    "table", "box"); "mixed" when a row's spans sit in different types; None for an unanswerable row.
    elements_by_doc maps a file name to the parser's elements (evaluation/parse.py), so this works for any format."""
    kinds = set()
    for g in row["gold"]:
        best, most = "text", 0
        for e in elements_by_doc[g["doc"]]:
            overlap = min(e["end"], g["end"]) - max(e["start"], g["start"])
            if overlap > most:
                best, most = TEXT_TYPES.get(e["type"], e["type"]), overlap
        kinds.add(best)
    if not kinds:
        return None
    return kinds.pop() if len(kinds) == 1 else "mixed"


def is_fully_covered(gold, chunks):
    """True only when every character of the gold span is covered. Reported next to is_hit, not used to rank.

    Shows how often a "hit" holds only part of the answer: if half-covered and fully-covered counts are far apart,
    many hits are partial and some may miss the key words (e.g. holding "in France" of "a region in France").
    """
    length = gold["end"] - gold["start"]
    return covered_characters(gold, chunks) == length
