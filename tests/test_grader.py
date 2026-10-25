# Unit tests for the grader. Each case comes from a worked example in GRADING_RULES.md.
# Run from the repo root:  .\.venv\Scripts\python.exe -m pytest -q
import random
from pathlib import Path

import pytest

from evaluation.grader import covered_characters, found_at_k, is_found, is_fully_covered, is_hit, reciprocal_rank

GOLD = {"doc": "Normans.txt", "start": 147, "end": 165}      # "a region in France", 18 characters (section 4)


def chunk(start, end, doc="Normans.txt"):
    return {"doc": doc, "start": start, "end": end}


# --- section 4 worked example -------------------------------------------------------------------
def test_chunk_contains_whole_answer():
    assert covered_characters(GOLD, [chunk(0, 2000)]) == 18
    assert is_hit(GOLD, [chunk(0, 2000)])


def test_exactly_half_counts_as_hit():
    assert covered_characters(GOLD, [chunk(156, 2156)]) == 9       # 156..165 = 9 of 18
    assert is_hit(GOLD, [chunk(156, 2156)])                        # 2 x 9 = 18 >= 18


def test_less_than_half_is_not_a_hit():
    assert covered_characters(GOLD, [chunk(160, 2160)]) == 5       # 160..165 = 5 of 18
    assert not is_hit(GOLD, [chunk(160, 2160)])


# --- only chunks from the same file count -------------------------------------------------------
def test_chunk_from_another_file_covers_nothing():
    assert covered_characters(GOLD, [chunk(0, 2000, doc="Rhine.txt")]) == 0
    assert not is_hit(GOLD, [chunk(0, 2000, doc="Rhine.txt")])


def test_no_chunks_covers_nothing():
    assert covered_characters(GOLD, []) == 0
    assert not is_hit(GOLD, [])


# --- edge case 1: answer cut between two chunks -------------------------------------------------
def test_split_answer_is_combined():
    gold = {"doc": "x.txt", "start": 1000, "end": 1100}            # 100 characters
    a, b = chunk(900, 1040, "x.txt"), chunk(1040, 1200, "x.txt")   # 40 + 60
    assert covered_characters(gold, [a]) == 40
    assert not is_hit(gold, [a])                                   # 40% alone: miss
    assert covered_characters(gold, [a, b]) == 100
    assert is_hit(gold, [a, b])                                    # together: hit


# --- edge case 9: overlapping chunks, shared characters counted once ------------------------------
def test_overlap_is_counted_once():
    gold = {"doc": "x.txt", "start": 1000, "end": 1100}
    a, b = chunk(1000, 1060, "x.txt"), chunk(1040, 1100, "x.txt")  # overlap 1040..1060
    assert covered_characters(gold, [a, b]) == 100                 # not 120


def test_same_chunk_twice_is_counted_once():
    gold = {"doc": "x.txt", "start": 1000, "end": 1100}
    a = chunk(1000, 1030, "x.txt")
    assert covered_characters(gold, [a, a]) == 30


# --- fully covered: the strict column next to the half rule (Kanwal's "in France" example) -------
def test_whole_answer_is_fully_covered():
    assert is_fully_covered(GOLD, [chunk(0, 2000)])


def test_half_is_a_hit_but_not_fully_covered():
    # the chunk holds "in France" (156..165), not "a region" -- a hit under the half rule, but it can't answer
    # "Is Normandy a country or city?", because the word "region" is in the half it doesn't hold
    assert is_hit(GOLD, [chunk(156, 2156)])
    assert not is_fully_covered(GOLD, [chunk(156, 2156)])


def test_split_chunks_together_are_fully_covered():
    gold = {"doc": "x.txt", "start": 1000, "end": 1100}
    a, b = chunk(900, 1040, "x.txt"), chunk(1040, 1200, "x.txt")
    assert not is_fully_covered(gold, [a])
    assert is_fully_covered(gold, [a, b])


def test_chunk_from_another_file_is_not_fully_covered():
    assert not is_fully_covered(GOLD, [chunk(0, 2000, doc="Rhine.txt")])


# --- section 5: combining a question's spans (gold_mode) -----------------------------------------
# Two passages far apart in one file, like ec-011 (embargo end date near the start, gas-station report ~8,500 later)
P1 = {"doc": "oil.txt", "start": 213, "end": 252}
P2 = {"doc": "oil.txt", "start": 8718, "end": 8848}


def test_all_mode_needs_every_passage():
    row = {"gold": [P1, P2], "gold_mode": "all"}
    assert not is_found(row, [chunk(0, 2000, "oil.txt")])                                  # only passage 1
    assert not is_found(row, [chunk(8000, 10000, "oil.txt")])                              # only passage 2
    assert is_found(row, [chunk(0, 2000, "oil.txt"), chunk(8000, 10000, "oil.txt")])       # both


def test_any_mode_needs_one_copy():
    row = {"gold": [P1, P2], "gold_mode": "any"}
    assert is_found(row, [chunk(0, 2000, "oil.txt")])
    assert is_found(row, [chunk(8000, 10000, "oil.txt")])
    assert not is_found(row, [chunk(3000, 5000, "oil.txt")])                               # neither


def test_single_span_row_has_no_gold_mode():
    row = {"gold": [GOLD]}                                                                  # one span, field absent
    assert is_found(row, [chunk(0, 2000)])
    assert not is_found(row, [chunk(160, 2160)])


def test_unanswerable_row_is_never_found():
    assert not is_found({"gold": []}, [chunk(0, 2000)])
    # the real trap is "all": with no pieces, "no piece is a miss" is True, so without the empty check it says found
    # (found by the 2026-10-18 deliberate-bug check: the line above alone passed even with the check removed)
    assert not is_found({"gold": [], "gold_mode": "all"}, [chunk(0, 2000)])


# --- Kanwal's boundary cases (answer = 1000..1099, i.e. start 1000, end 1100; end is not included) ----
# These are where off-by-one bugs live: counting 1000..1099 by hand gives 99 if you forget the +1; it is 100.
BOX = {"doc": "x.txt", "start": 1000, "end": 1100}


def test_b1_chunk_ends_exactly_where_answer_starts():
    assert covered_characters(BOX, [chunk(900, 1000, "x.txt")]) == 0       # boxes 900..999: none shared


def test_b2_chunk_starts_exactly_where_answer_ends():
    assert covered_characters(BOX, [chunk(1100, 1200, "x.txt")]) == 0      # boxes 1100..1199: none shared


def test_b3_chunk_is_exactly_the_answer():
    assert covered_characters(BOX, [chunk(1000, 1100, "x.txt")]) == 100    # 1100 - 1000, not 99


def test_b4_chunk_inside_the_answer():
    assert covered_characters(BOX, [chunk(1020, 1050, "x.txt")]) == 30     # boxes 1020..1049


def test_b5_chunk_reaches_one_character_in():
    assert covered_characters(BOX, [chunk(900, 1001, "x.txt")]) == 1       # only box 1000


# --- Kanwal's is_hit cases: odd lengths, tiny answers, long answers -----------------------------
# H2 is the trap: half of 17 is 8.5, so 8 letters is LESS than half. A grader using integer division
# (covered >= 17 // 2, i.e. >= 8) would wrongly call it a hit; "2 x covered >= length" does not.
def odd(n_covered, length):
    gold = {"doc": "x.txt", "start": 0, "end": length}
    return gold, [chunk(0, n_covered, "x.txt")]


def test_h1_odd_length_9_of_17_is_a_hit():
    assert is_hit(*odd(9, 17))            # 18 >= 17


def test_h2_odd_length_8_of_17_is_a_miss():
    assert not is_hit(*odd(8, 17))        # 16 < 17 -- 8 is below 8.5


def test_h3_one_letter_answer_fully_held_is_a_hit():
    assert is_hit(*odd(1, 1))             # e.g. the answer "7"


def test_h4_long_answer_exactly_half_is_a_hit():
    assert is_hit(*odd(240, 480))         # hw-016-sized answer, 480 >= 480


def test_h5_long_answer_one_short_of_half_is_a_miss():
    assert not is_hit(*odd(239, 480))     # 478 < 480


# --- Kanwal's is_fully_covered cases (answer = boxes 1000..1099, i.e. start 1000, end 1100) ------
# F1 is the instructive one: letters OUTSIDE the answer are ignored, so a chunk that spills over on
# both sides still fully covers it. "Fully covered" means nothing of the answer is missing, not
# that nothing extra is included.
def test_f1_chunk_spilling_over_both_sides_is_fully_covered():
    assert is_fully_covered(BOX, [chunk(999, 1101, "x.txt")])                     # boxes 999..1100


def test_f2_chunk_one_letter_short_is_not_fully_covered():
    assert not is_fully_covered(BOX, [chunk(1000, 1099, "x.txt")])                # boxes 1000..1098


def test_f3_two_chunks_meeting_exactly_are_fully_covered():
    assert is_fully_covered(BOX, [chunk(1000, 1050, "x.txt"), chunk(1050, 1100, "x.txt")])


def test_f4_two_chunks_with_a_one_letter_gap_are_not_fully_covered():
    assert not is_fully_covered(BOX, [chunk(1000, 1050, "x.txt"), chunk(1051, 1100, "x.txt")])  # box 1050 missing


# --- Kanwal's own cases: add more here from the real data ----------------------------------------
# R1: an empty answer key (start 147, end 147) has 0 letters. Without a check, "2 x 0 >= 0" says HIT
# even when search returned nothing. The grader must stop with an error instead.
def test_r1_empty_answer_key_is_an_error_not_a_hit():
    empty = {"doc": "Normans.txt", "start": 147, "end": 147}
    with pytest.raises(ValueError):
        is_hit(empty, [])
    with pytest.raises(ValueError):
        is_fully_covered(empty, [])

# R2: a chunk with the right positions but the WRONG file, next to a chunk from the right file.
# Rhine 147..165 holds 0 letters of the answer; Normans 160..2160 holds 5 (160..164). 5 of 18: miss.
# Catches a grader that checks the file name only once instead of for every chunk.
def test_r2_wrong_file_chunk_next_to_right_file_chunk():
    a = chunk(147, 165, doc="Rhine.txt")
    b = chunk(160, 2160)                                                  # Normans.txt
    assert covered_characters(GOLD, [a, b]) == 5                          # not 18
    assert not is_hit(GOLD, [a, b])                                       # 2 x 5 = 10 < 18

# R3: "all" mode with the two needed pieces in TWO different files ("How many years older is Tom than Rex?").
# No current question is like this (checked 2026-10-18: all 20 multi-span rows keep their spans in one file);
# kept for new questions from Oct 27 and query decomposition. Also guards against a tempting shortcut:
# adding both pieces' letters into one pile (29 of 58 = half = "found") instead of judging each piece.
def test_r3_all_mode_pieces_in_two_files():
    tom = {"doc": "cats.txt", "start": 0, "end": 29}
    rex = {"doc": "dogs.txt", "start": 0, "end": 29}
    row = {"gold": [tom, rex], "gold_mode": "all"}
    assert not is_found(row, [chunk(0, 2000, "cats.txt")])                               # only Tom: not found
    assert is_found(row, [chunk(0, 2000, "cats.txt"), chunk(0, 2000, "dogs.txt")])      # both: found

# Mode spelling (Kanwal): capitals are ignored, "All" means "all". Any other word is an error, so a typo
# never quietly falls back to the more generous "any".
def test_mode_ignores_capitals():
    row = {"gold": [P1, P2], "gold_mode": "All"}
    assert not is_found(row, [chunk(0, 2000, "oil.txt")])                                  # treated as "all"


def test_unknown_mode_is_an_error():
    row = {"gold": [P1, P2], "gold_mode": "every"}
    with pytest.raises(ValueError):
        is_found(row, [chunk(0, 2000, "oil.txt")])


# Real file (Kanwal): the old Windows line-ending bug shifted every position. If it ever comes back,
# position 147..165 of the real Normans.txt is no longer "a region in France", and this test fails.
def test_real_normans_file_has_the_answer_at_147():
    path = Path(__file__).resolve().parent.parent / "evaluation" / "squad" / "docs" / "Normans.txt"
    text = open(path, encoding="utf-8", newline="").read()       # newline="": keep \r if present, don't hide it
    assert "\r" not in text
    assert text[147:165] == "a region in France"

# R4 (Kanwal: option a): a chunk whose end is not after its start (e.g. 6000..5000, one loop step too many
# in OUR chunker) is a bug, not a quiet 0. The grader stops with an error so the bug shows on the first run.
def test_r4_broken_chunk_is_an_error():
    with pytest.raises(ValueError):
        covered_characters(BOX, [chunk(6000, 5000, "x.txt")])        # end before start
    with pytest.raises(ValueError):
        covered_characters(BOX, [chunk(1000, 1000, "x.txt")])        # no letters at all

# Test 2 (Kanwal): "all" does NOT mean each piece needs its own chunk. One chunk holding both pieces is enough.
# Real case: ec-013, whose two pieces are within 958 letters of each other (checked 2026-10-18).
def test_all_mode_one_chunk_can_hold_both_pieces():
    tom = {"doc": "pets.txt", "start": 0, "end": 29}       # "Tom the cat was born in 2010."
    rex = {"doc": "pets.txt", "start": 30, "end": 59}      # "Rex the dog was born in 2015."
    row = {"gold": [tom, rex], "gold_mode": "all"}
    assert is_found(row, [chunk(0, 2000, "pets.txt")])


# --- section 6: found in top k, and reciprocal rank (MRR = average of reciprocal rank over questions) ----
# A ranked list = the search's chunks, best first. "junk" chunks hold none of the answer.
ROW = {"gold": [GOLD]}                                                  # "a region in France", Normans 147..165
JUNK = chunk(5000, 7000)                                                # same file, far from the answer
HIT = chunk(0, 2000)                                                    # holds the whole answer


def ranked(position_of_hit, length=10):
    """A list of `length` chunks where the answer chunk sits at `position_of_hit` (1 = first)."""
    out = [JUNK] * length
    out[position_of_hit - 1] = HIT
    return out


def test_found_at_rank_1():
    assert reciprocal_rank(ROW, ranked(1)) == 1.0
    assert found_at_k(ROW, ranked(1), 1)


def test_found_at_rank_3():
    lst = ranked(3)
    assert not found_at_k(ROW, lst, 1)
    assert found_at_k(ROW, lst, 3) and found_at_k(ROW, lst, 5) and found_at_k(ROW, lst, 10)   # once found, stays found
    assert reciprocal_rank(ROW, lst) == 1 / 3


def test_found_only_at_rank_11_counts_as_zero():
    lst = ranked(11, length=50)                                         # lists run to 50, but MRR looks at 10
    assert not found_at_k(ROW, lst, 10)
    assert reciprocal_rank(ROW, lst) == 0.0


def test_empty_list_counts_as_zero():
    assert reciprocal_rank(ROW, []) == 0.0


def test_split_answer_is_found_where_the_second_half_arrives():
    gold = {"doc": "x.txt", "start": 1000, "end": 1100}
    row = {"gold": [gold]}
    lst = [JUNK] * 10
    lst[1] = chunk(900, 1040, "x.txt")                                  # rank 2: 40 of 100, miss alone
    lst[4] = chunk(1040, 1200, "x.txt")                                 # rank 5: the other 60
    assert not found_at_k(row, lst, 4)
    assert found_at_k(row, lst, 5)
    assert reciprocal_rank(row, lst) == 1 / 5


def test_all_mode_is_found_where_the_last_piece_arrives():
    row = {"gold": [P1, P2], "gold_mode": "all"}
    lst = [JUNK] * 10
    lst[0] = chunk(0, 2000, "oil.txt")                                  # rank 1: piece 1
    lst[3] = chunk(8000, 10000, "oil.txt")                              # rank 4: piece 2
    assert reciprocal_rank(row, lst) == 1 / 4


def test_repeated_answer_chunk_is_found_at_its_first_rank():
    lst = [JUNK, HIT, HIT] + [JUNK] * 7                                 # same answer chunk at ranks 2 and 3
    assert reciprocal_rank(ROW, lst) == 0.5                             # found at 2; the repeat changes nothing


# Safety net (Kanwal): an unanswerable question (no answer location, e.g. hw-012) must never be scored for search.
# The run command skips them; if one slips through, stop instead of a quiet 0 that lowers MRR.
def test_unanswerable_question_cannot_be_scored_for_search():
    hw012 = {"id": "hw-012", "gold": []}
    with pytest.raises(ValueError):
        reciprocal_rank(hw012, [HIT])
    with pytest.raises(ValueError):
        found_at_k(hw012, [HIT], 1)


# --- a second, dumb way of counting, compared on 2,000 random cases ------------------------------------------
# slow_count checks one letter position at a time: "is this position inside some chunk of the same file?"
# It is too slow for real use but obviously correct. If it ever disagrees with covered_characters, one is wrong.
def slow_count(gold, chunks):
    n = 0
    for p in range(gold["start"], gold["end"]):
        if any(c["doc"] == gold["doc"] and c["start"] <= p < c["end"] for c in chunks):
            n += 1
    return n


def test_covered_characters_matches_a_slow_count_on_random_cases():
    rng = random.Random(42)                                             # fixed seed: same cases every run
    for _ in range(2000):
        def piece():
            s = rng.randint(0, 200)
            return {"doc": rng.choice(["a.txt", "b.txt"]), "start": s, "end": s + rng.randint(1, 80)}
        gold = piece()
        chunks = [piece() for _ in range(rng.randint(0, 5))]
        assert covered_characters(gold, chunks) == slow_count(gold, chunks), (gold, chunks)
        shuffled = chunks[:]
        rng.shuffle(shuffled)
        assert covered_characters(gold, shuffled) == covered_characters(gold, chunks)    # order never matters
        if is_fully_covered(gold, chunks):
            assert is_hit(gold, chunks)                                                   # fully covered is always a hit


# Fully covered in the top k (GRADING_RULES section 6): same any/all logic, stricter test per span.
def test_found_at_k_with_the_fully_covered_test():
    half = [chunk(156, 2156)] + [JUNK] * 9                              # holds "in France" only: 9 of 18
    assert found_at_k(ROW, half, 10)                                    # a hit under the half rule
    assert not found_at_k(ROW, half, 10, span_test=is_fully_covered)    # but not fully covered
    assert found_at_k(ROW, ranked(2), 10, span_test=is_fully_covered)   # the whole answer at rank 2


# --- touched, text budget, where the answer sits (GRADING_RULES section 6; DECISIONS 2026-10-24) ------------
from evaluation.grader import answer_location, found_within_budget, is_touched, within_budget


def test_touched_needs_only_one_character():
    assert is_touched(BOX, [chunk(900, 1001, "x.txt")])                  # only box 1000
    assert not is_touched(BOX, [chunk(900, 1000, "x.txt")])              # ends exactly where the answer starts


# A fake tokenizer for the budget tests: one token per character, so the numbers are easy to check by eye.
def count(text):
    return len(text)


def keep_end(text, n):
    return min(n, len(text))


def text_chunk(start, length, doc="x.txt"):
    return {"doc": doc, "start": start, "end": start + length, "text": "x" * length}


def test_budget_takes_whole_chunks_then_cuts_the_one_that_crosses_the_limit():
    ranked = [text_chunk(0, 6), text_chunk(100, 6), text_chunk(200, 6)]
    taken = within_budget(ranked, 10, count, keep_end)
    assert [(c["start"], c["end"]) for c in taken] == [(0, 6), (100, 104)]   # 6 + the first 4 of the next


def test_answer_past_the_budget_cut_is_not_found_inside_it_is():
    ranked = [text_chunk(0, 6), text_chunk(100, 6)]
    late = {"gold": [{"doc": "x.txt", "start": 104, "end": 106}]}             # last 2 characters of chunk 2
    early = {"gold": [{"doc": "x.txt", "start": 100, "end": 103}]}            # first 3 characters of chunk 2
    assert not found_within_budget(late, ranked, 10, count, keep_end)
    assert found_within_budget(early, ranked, 10, count, keep_end)


def test_budget_counts_repeated_text_every_time_it_is_sent():
    same = text_chunk(0, 6)
    taken = within_budget([same, same, text_chunk(100, 6)], 12, count, keep_end)
    assert len(taken) == 2                                                    # 6 + 6: the third chunk gets nothing


def test_budget_reads_at_most_50_chunks():
    ranked = [text_chunk(i * 10, 1) for i in range(80)]
    assert len(within_budget(ranked, 1000, count, keep_end)) == 50


def test_where_the_answer_sits_uses_the_element_holding_most_of_it():
    elements = {"p.md": [{"type": "paragraph", "start": 0, "end": 50}, {"type": "code", "start": 52, "end": 120},
                         {"type": "box", "start": 122, "end": 200}]}
    assert answer_location({"gold": [{"doc": "p.md", "start": 60, "end": 80}]}, elements) == "code"
    assert answer_location({"gold": [{"doc": "p.md", "start": 10, "end": 20}]}, elements) == "text"
    assert answer_location({"gold": [{"doc": "p.md", "start": 45, "end": 70}]}, elements) == "code"   # mostly code
    two = {"gold": [{"doc": "p.md", "start": 10, "end": 20}, {"doc": "p.md", "start": 130, "end": 140}]}
    assert answer_location(two, elements) == "mixed"
    assert answer_location({"gold": []}, elements) is None

# --- "all" with copies: AND across pieces, OR across the copies of each piece (DECISIONS 2026-10-24) ------------
# K23 "Are tags used in Swagger UI?": piece 1 (tags are used by the docs UI) has 2 copies, piece 2 (the docs UI is
# Swagger UI) has 3; any copy of each piece together answers the question.
K23 = {"gold_mode": "all", "gold": [
    {"doc": "config.md", "start": 100, "end": 190, "piece": 1},          # copy A1
    {"doc": "bigger.md", "start": 200, "end": 290, "piece": 1},          # copy A2
    {"doc": "first.md", "start": 300, "end": 400, "piece": 2},           # copy B1
    {"doc": "index.md", "start": 500, "end": 600, "piece": 2},           # copy B2
    {"doc": "meta.md", "start": 700, "end": 730, "piece": 2},            # copy B3
]}


def test_any_copy_of_each_piece_together_is_found():
    for a in (chunk(0, 2000, "config.md"), chunk(0, 2000, "bigger.md")):
        for b in (chunk(0, 2000, "first.md"), chunk(0, 2000, "index.md"), chunk(0, 2000, "meta.md")):
            assert is_found(K23, [a, b])                                  # all 6 combinations count


def test_copies_of_one_piece_alone_are_not_found():
    assert not is_found(K23, [chunk(0, 2000, "config.md"), chunk(0, 2000, "bigger.md")])   # two copies of piece 1 only
    assert not is_found(K23, [chunk(0, 2000, "index.md")])                                  # piece 2 only


def test_all_rows_without_piece_numbers_work_as_before():
    row = {"gold": [P1, P2], "gold_mode": "all"}                         # no "piece": each span its own piece
    assert not is_found(row, [chunk(0, 2000, "oil.txt")])
    assert is_found(row, [chunk(0, 2000, "oil.txt"), chunk(8000, 10000, "oil.txt")])


def test_reciprocal_rank_counts_the_rank_where_the_last_piece_arrives_with_any_copy():
    lst = [chunk(0, 2000, "bigger.md")] + [JUNK] * 3 + [chunk(0, 2000, "meta.md")] + [JUNK] * 5
    assert reciprocal_rank(K23, lst) == 1 / 5                           # copy A2 at rank 1, copy B3 at rank 5

# --- share of pieces found: partial credit for "all" rows (GRADING_RULES section 5; Kanwal 2026-10-07) ---------
def test_share_counts_pieces_not_copies():
    from evaluation.grader import share_found
    assert share_found(K23, [chunk(0, 2000, "config.md"), chunk(0, 2000, "bigger.md")]) == 0.5   # 2 copies, 1 piece
    assert share_found(K23, [chunk(0, 2000, "meta.md")]) == 0.5                                 # piece 2 only
    assert share_found(K23, [chunk(0, 2000, "bigger.md"), chunk(0, 2000, "index.md")]) == 1.0
    assert share_found(K23, [JUNK]) == 0.0


def test_share_of_a_list_with_six_of_eight_items():
    from evaluation.grader import share_found
    row = {"gold_mode": "all", "gold": [{"doc": "t.md", "start": 100 * i, "end": 100 * i + 20, "piece": i + 1}
                                        for i in range(8)]}
    assert share_found(row, [chunk(0, 590, "t.md")]) == 6 / 8           # items at 0..520 hit, 600 and 700 not


def test_share_of_an_any_row_is_one_or_zero():
    from evaluation.grader import share_at_k
    row = {"gold": [P1]}
    assert share_at_k(row, [chunk(0, 2000, "oil.txt")], 10) == 1.0
    assert share_at_k(row, [JUNK] * 10 + [chunk(0, 2000, "oil.txt")], 10) == 0.0               # rank 11: outside


def test_share_at_k_refuses_unanswerable_rows():
    from evaluation.grader import share_at_k
    with pytest.raises(ValueError):
        share_at_k({"id": "x", "gold": []}, [JUNK], 10)
