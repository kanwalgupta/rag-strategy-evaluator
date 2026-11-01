# Plain Python for the question writer (DECISIONS 2026-10-31): cut files into sections and turn quotes into exact positions.
# No model is used here: a quote is in the file or it is not.
import re

from evaluation.check_questions import bad_ending, bad_start

MIN_SECTION = 120                                     # characters; a shorter section joins the next one


def sections(name, text, elements):
    """Heading to heading, none of the tested chunkings. Returns [(file, start, end)]. A very short section joins the
    next one, so it has something to say. Text with no headings is one section per element."""
    starts = [e["start"] for e in elements if e["type"] == "heading"] or [e["start"] for e in elements]
    if not starts:
        return []
    if starts[0] != 0:
        starts = [0] + starts
    out, cur = [], 0
    for end in starts[1:] + [len(text)]:
        if end - cur >= MIN_SECTION:
            out.append((name, cur, end))
            cur = end
    if cur < len(text):                               # a short tail joins the last section
        if out:
            out[-1] = (name, out[-1][1], len(text))
        else:
            out.append((name, cur, len(text)))
    return out


def trim(text, start, end):
    """Rule 8.3 on a quote: drop leading and trailing space and punctuation until the checker accepts it."""
    while start < end and text[start].isspace():      # spaces first: the checker refuses both ends at once
        start += 1
    while start < end and text[end - 1].isspace():
        end -= 1
    while start < end and bad_start(text[start:end]):
        start += 1
    while start < end and bad_ending(text[start:end]):
        end -= 1
    return start, end


def locate(quote, text, low=0, high=None):
    """Exact position of a quote inside text[low:high], trimmed by rule 8.3, or None. The first match counts. A quote
    that isn't found exactly is rejected, never repaired."""
    high = len(text) if high is None else high
    quote = quote.strip()
    if not quote:
        return None
    i = text.find(quote, low, high)
    if i < 0:
        return None
    start, end = trim(text, i, i + len(quote))
    return (start, end) if start < end else None


def key_terms(*texts):
    """The words a copy search looks for: code names and capitalised names, then longer ordinary words."""
    terms = set()
    for t in texts:
        terms |= {m.lower() for m in re.findall(r"`([^`\n]{2,40})`", t)}
        terms |= {m.lower() for m in re.findall(r"\b[A-Za-z_]*[_.][A-Za-z_.]+\b", t)}
        terms |= {m.lower() for m in re.findall(r"\b[A-Z][A-Za-z0-9]{3,}\b", t)}
        terms |= {m.lower() for m in re.findall(r"\b[a-z]{7,}\b", t)}
    return sorted(terms)
