# Parsers: turn a document into typed elements with exact character positions (DECISIONS 2026-10-24, layer 1).
# An element is {"type", "start", "end"} with text == document[start:end]; types: heading, paragraph, code, list,
# table, box. Chunking and the "where the answer sits" label work on these types, never on a file format's marks,
# so a later parser (HTML, PDF) only has to produce the same elements.
import re

LIST_ITEM = re.compile(r"^\s*([-*+]|\d+[.)])\s")
FENCE = re.compile(r"^(`{3,}|~{3,})")                             # ``` or ~~~, three or more
HEADING = re.compile(r"^ {0,3}#{1,6}(\s|$)")                     # "# Title"; not "#hashtag", not indented 4+ (code)


def _closes(line, fence):
    """A closing fence: the same character, at least as long, and nothing else (an inner ```html opens, never closes)."""
    s = line.strip()
    return s.startswith(fence) and set(s) == {fence[0]}


def _lines(text):
    """(start, end, line) for every line; end excludes the newline."""
    pos = 0
    for line in text.split("\n"):
        yield pos, pos + len(line), line
        pos += len(line) + 1


def parse_text(text):
    """Plain text (e.g. the SQuAD files): paragraphs separated by blank lines."""
    out, start, end = [], None, None
    for s, e, line in _lines(text):
        if line.strip():
            start = s if start is None else start
            end = e
        elif start is not None:
            out.append({"type": "paragraph", "start": start, "end": end})
            start = None
    if start is not None:
        out.append({"type": "paragraph", "start": start, "end": end})
    return out


def parse_markdown(text):
    """Markdown: fenced code (``` ... ```), boxes (/// kind ... ///), headings (#), tables (|), lists, paragraphs.

    A box is one element even when it holds code inside. A list runs across blank lines while the next line is still
    a list item or indented.
    """
    lines = list(_lines(text))
    out, i, n = [], 0, len(lines)

    def add(kind, a, b):
        out.append({"type": kind, "start": lines[a][0], "end": lines[b][1]})

    while i < n:
        s = lines[i][2].strip()
        if not s:
            i += 1
            continue
        if FENCE.match(s):                                        # code: up to the matching closing fence
            fence = FENCE.match(s).group(1)
            j = i + 1
            while j < n and not _closes(lines[j][2], fence):
                j += 1
            add("code", i, min(j, n - 1))
            i = j + 1
        elif re.match(r"^///\s*\w", s):                           # box: up to a line that is only ///
            j, fence = i + 1, None
            while j < n:
                t = lines[j][2].strip()
                if fence is None and FENCE.match(t):
                    fence = FENCE.match(t).group(1)
                elif fence is not None and _closes(t, fence):
                    fence = None
                elif t == "///" and fence is None:
                    break
                j += 1
            add("box", i, min(j, n - 1))
            i = j + 1
        elif HEADING.match(lines[i][2]):
            add("heading", i, i)
            i += 1
        elif s.startswith("|"):
            j = i
            while j + 1 < n and lines[j + 1][2].strip().startswith("|"):
                j += 1
            add("table", i, j)
            i = j + 1
        elif LIST_ITEM.match(lines[i][2]):
            j = i
            while j + 1 < n:
                nxt = lines[j + 1][2]
                if nxt.strip() and (LIST_ITEM.match(nxt) or nxt.startswith((" ", "\t"))):
                    j += 1
                elif not nxt.strip():                             # a blank line: continue only if the list goes on
                    k = j + 1
                    while k < n and not lines[k][2].strip():
                        k += 1
                    if k < n and (LIST_ITEM.match(lines[k][2]) or lines[k][2].startswith((" ", "\t"))):
                        j = k
                    else:
                        break
                else:
                    break
            add("list", i, j)
            i = j + 1
        else:                                                     # paragraph: until a blank line or another block
            j = i
            while j + 1 < n:
                t = lines[j + 1][2]
                ts = t.strip()
                if (not ts or FENCE.match(ts) or HEADING.match(t) or ts.startswith("|") or re.match(r"^///\s*\w", ts)
                        or LIST_ITEM.match(t)):
                    break
                j += 1
            add("paragraph", i, j)
            i = j + 1
    return out


READABLE = (".txt", ".md")                                      # formats with a parser today; PDF is planned next


def parse(name, text):
    """Pick the parser by file extension."""
    return parse_markdown(text) if name.endswith(".md") else parse_text(text)


def unreadable(folder):
    """Files in a documents folder that no parser reads yet, counted by extension, so a run says what it skipped
    instead of silently leaving documents out (DECISIONS 2026-10-24)."""
    from collections import Counter
    from pathlib import Path
    return dict(Counter(p.suffix.lower() or "(no extension)" for p in sorted(Path(folder).iterdir())
                        if p.is_file() and p.suffix.lower() not in READABLE))
