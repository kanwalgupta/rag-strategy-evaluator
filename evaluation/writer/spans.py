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


SILENT = re.compile(r"(?i)\b(does not|doesn't|do not|don't) (say|state|cover|mention|describe|explain|specify|address)\b"
                    r"|\bnot (mentioned|described|stated|covered|specified|given|explained)\b|\bnothing (more )?(is )?said\b")
VOICE = re.compile(r"(?i)\bthe (text|passage|snippet|quote|excerpt|sequence given|section|facts)\b|\baccording to\b|\bI can(no|')t\b")


def says_silent(answer):
    """True when an answer claims the documents are silent. Allowed only where absence was proved."""
    return bool(SILENT.search(answer))


def writer_voice(answer):
    """True when an answer talks about the text it was shown instead of answering."""
    return bool(VOICE.search(answer))


LEANS_BACK = re.compile(r"^(This|It|They|These|Those|That|Its|Their|Here|Such|And|But|So|Then|Also|Because|By doing)\b")
CHANGE = re.compile(r"(?i)\b(deprecated|replaced|no longer|previously|used to|was changed|older versions?)\b")
FENCE = re.compile(r"```.*?```", re.S)
OUTDATED = re.compile(r"(?i)\b(deprecated|replaced by|no longer (supported|recommended|needed))\b")   # stronger than CHANGE
HEADING = re.compile(r"^(#{1,6}) +(.+)$", re.M)


def heading_trail(text, pos):
    """The headings above a position, from the file's top level down: a section inherits what its parents say about it,
    such as a heading 'Alternative Events (deprecated)' above the section that shows them (review: qw-006)."""
    trail = {}
    for m in HEADING.finditer(FENCE.sub(lambda f: " " * len(f.group()), text[:pos])):
        level = len(m.group(1))
        trail = {k: v for k, v in trail.items() if k < level}
        trail[level] = m.group(2).strip()
    return " > ".join(trail[k] for k in sorted(trail))


def in_prose(term, text):
    """True when a name appears in the text outside fenced code: a name met only in example code is the example's, not the tool's."""
    return term.lower() in FENCE.sub(" ", text).lower()


def leans_back(text):
    """True when marked text opens by pointing at what came before it, so it may not make sense alone."""
    return bool(LEANS_BACK.match(text))


def spread_out(row):
    """True when no single file holds every needed piece: search must collect pieces from different pages."""
    pieces = {}
    for g in row.get("gold") or []:
        pieces.setdefault(g.get("piece", 0), set()).add(g["doc"])
    return len(pieces) > 1 and not set.intersection(*pieces.values())


def shared_words(question, text):
    """The share of a question's longer words that appear in the text. Plain Python: a paraphrase is measured, not judged."""
    words = {w for w in re.findall(r"[a-z0-9_]+", question.lower()) if len(w) > 3}
    return len(words & set(re.findall(r"[a-z0-9_]+", text.lower()))) / max(len(words), 1)


def clean_span(text, start, end):
    """Drop list bullets and fence lines from the edges of a marked span, then apply rule 8.3."""
    start, end = trim(text, start, end)
    while True:
        head = re.match(r"(?:[-*+]\s+|\d+[.)]\s+|```\w*\n)", text[start:end])
        if not head:
            break
        start, end = trim(text, start + head.end(), end)
    tail = re.search(r"\n```$", text[start:end])
    return trim(text, start, end - len(tail.group())) if tail else (start, end)


def exact_copies(span_text, corpus):
    """Every place the same text appears, across all files. Free, and it finds what a judge can miss."""
    out = []
    for doc, text in corpus.items():
        i = text.find(span_text)
        while i >= 0:
            out.append({"doc": doc, "start": i, "end": i + len(span_text), "text": span_text})
            i = text.find(span_text, i + len(span_text))
    return out


def key_terms(*texts):
    """The words a copy search looks for: code names and capitalised names, then longer ordinary words."""
    terms = set()
    for t in texts:
        terms |= {m.lower() for m in re.findall(r"`([^`\n]{2,40})`", t)}
        terms |= {m.lower() for m in re.findall(r"\b[A-Za-z_]*[_.][A-Za-z_.]+\b", t)}
        terms |= {m.lower() for m in re.findall(r"\b[A-Z][A-Za-z0-9]{3,}\b", t)}
        terms |= {m.lower() for m in re.findall(r"\b[a-z]{7,}\b", t)}
    return sorted(terms)
