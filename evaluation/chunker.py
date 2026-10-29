# The chunker: cuts each document into pieces of at most a fixed number of tokens, only between words, keeping
# each piece's exact character positions in the file, so the grader can compare them with the answer positions.
# Tokens are counted with bge-small's own tokenizer (the model that reads the chunks), as decided 2026-10-17.
# Overlap = 10% of chunk size (DECISIONS 2026-10-18): with 500 tokens, each chunk repeats the last 50 of the one before.
from pathlib import Path

MODEL = "BAAI/bge-small-en-v1.5"
MODEL_REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"   # exact version on Hugging Face, so an update can't change results
MODEL_LIMIT = 512                     # bge-small reads at most 512 tokens, including its 2 special tokens


def load_tokenizer():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_REVISION)
    tok.model_max_length = 10**9      # we tokenize whole files to find cut points; silences the "too long" warning
    return tok


def chunk_text(doc, text, tokenizer, size=500, overlap_ratio=0.10):
    """Cut one file's text into chunks of at most `size` tokens, cutting only between words.

    Returns a list of {"doc", "start", "end", "text"} where text == the file's text[start:end] exactly.
    A cut that would land inside a word (e.g. "Saint Got|thard") moves back to the start of that word, so a
    chunk never grows past `size`. Each next chunk starts `overlap` tokens before the previous one ended,
    moved to the start of a word as well (back first; if no word starts close behind, ahead, never past the
    previous chunk's end). A "word" longer than a whole chunk (e.g. a huge URL) keeps a hard cut.
    Marina's PR #2 review; DECISIONS 2026-10-21.
    """
    overlap = round(size * overlap_ratio)
    offsets = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
    n = len(offsets)                                  # number of tokens in the file
    # a token starts a word when there is a space (or the start of the file) right before it
    word_start = [i == 0 or offsets[i][0] > offsets[i - 1][1] for i in range(n)]
    chunks = []
    first = 0                                         # index of the first token of the current chunk
    while first < n:
        stop = min(first + size, n)                   # one past the last token of the current chunk
        if stop < n and not word_start[stop]:         # the cut would split a word
            cut = stop - 1
            while cut > first and not word_start[cut]:
                cut -= 1                              # walk back to the start of that word
            if cut > first:
                stop = cut                            # otherwise one word fills the chunk: keep the hard cut
        start = offsets[first][0]                     # character where the first token begins
        end = offsets[stop - 1][1]                    # character where the last token ends
        chunks.append({"doc": doc, "start": start, "end": end, "text": text[start:end]})
        if stop == n:                                 # this chunk reached the end of the file
            break
        nxt = max(stop - overlap, first + 1)          # the next chunk repeats the last `overlap` tokens
        lowest = max(first + 1, nxt - overlap)        # move back at most another `overlap` tokens
        back = nxt
        while back > lowest and not word_start[back]:
            back -= 1
        if word_start[back]:
            nxt = back                                # start the next chunk at the start of a word
        else:                                         # no word start close behind: try just ahead instead,
            ahead = nxt                               # but never past `stop`, so no text is left out
            while ahead < stop and not word_start[ahead]:
                ahead += 1
            if word_start[ahead]:
                nxt = ahead
        first = max(nxt, first + 1)                   # always move forward
    return chunks


BLOCKS = {"code", "list", "table", "box"}
SHORT_OUTRO = 60                                      # tokens: a paragraph this short after a block explains it


def _units(elements, text, tokenizer):
    """Group one section's elements into units that must never be split (DECISIONS 2026-10-24):
    a heading joins what follows it; a block (code, list, table, box) joins the paragraph just before it, and a short
    paragraph just after it, unless that paragraph ends with ':' (then it introduces the next block)."""
    units = []
    for e in elements:
        kind = e["type"]
        piece = text[e["start"]:e["end"]]
        prev = units[-1] if units else None
        if prev and prev[-1]["type"] == "heading":                       # a heading never stands alone
            prev.append(e)
        elif kind in BLOCKS and prev and prev[-1]["type"] == "paragraph":
            prev.append(e)                                               # intro paragraph + block
        elif (kind == "paragraph" and prev and prev[-1]["type"] in BLOCKS and not piece.rstrip().endswith(":")
              and len(tokenizer(piece, add_special_tokens=False)["input_ids"]) <= SHORT_OUTRO):
            prev.append(e)                                               # block + short explanation after it
        else:
            units.append([e])
    return [(u[0]["start"], u[-1]["end"]) for u in units]


def chunk_structure(doc, text, tokenizer, size=500, overlap_ratio=0.10):
    """Cut along the document's own structure, from the parser's typed elements (evaluation/parse.py).

    A section (a heading and everything under it; in a file without headings, each paragraph) never shares a chunk
    with another section. Within a section, whole units are packed into chunks of at most `size` tokens and never
    split; only a unit too big for one chunk is cut by the size rule (between words, with overlap).
    """
    from evaluation.parse import parse
    elements = parse(doc, text)
    if any(e["type"] == "heading" for e in elements):
        sections, current = [], []
        for e in elements:
            if e["type"] == "heading" and current:
                sections.append(current)
                current = []
            current.append(e)
        if current:
            sections.append(current)
    else:
        sections = None                                                  # no headings: each unit is its own section

    count = lambda a, b: len(tokenizer(text[a:b], add_special_tokens=False)["input_ids"])
    if sections is None:
        sections = [[{"type": "unit", "start": a, "end": b}] for a, b in _units(elements, text, tokenizer)]
    chunks = []

    def emit(a, b):
        chunks.append({"doc": doc, "start": a, "end": b, "text": text[a:b]})

    for section in sections:
        start = end = None
        units = ([(section[0]["start"], section[0]["end"])] if section[0]["type"] == "unit"
                 else _units(section, text, tokenizer))
        for a, b in units:
            if count(a, b) > size:                                       # one unit alone is too big: size rule
                if start is not None:
                    emit(start, end)
                    start = None
                for c in chunk_text(doc, text[a:b], tokenizer, size, overlap_ratio):
                    emit(a + c["start"], a + c["end"])
            elif start is None:
                start, end = a, b
            elif count(start, b) <= size:
                end = b                                                  # the unit fits: add it
            else:
                emit(start, end)
                start, end = a, b
        if start is not None:
            emit(start, end)
    return chunks


def check_chunks(chunks, tokenizer, file_texts):
    """Stops with an error if any chunk is wrong. Run on every chunk before searching."""
    for c in chunks:
        if c["end"] <= c["start"]:
            raise ValueError(f"chunk has no letters: {c['doc']} {c['start']}..{c['end']}")
        if file_texts[c["doc"]][c["start"]:c["end"]] != c["text"]:
            raise ValueError(f"chunk text does not match the file at its positions: {c['doc']} {c['start']}")
        n_tokens = len(tokenizer(c["text"], add_special_tokens=True)["input_ids"])
        if n_tokens > MODEL_LIMIT:
            raise ValueError(f"chunk is {n_tokens} tokens, over bge-small's {MODEL_LIMIT}: {c['doc']} {c['start']}")


def chunk_corpus(docs_dir, tokenizer, size=500, overlap_ratio=0.10, method="size"):
    """Chunk every .txt and .md file in docs_dir (sorted by name, so the order is the same every run) and check them.
    method = "size" (fixed number of tokens) or "structure" (the document's own structure)."""
    cut = {"size": chunk_text, "structure": chunk_structure}[method]
    file_texts = {}
    chunks = []
    from evaluation.parse import READABLE
    paths = sorted(p for p in Path(docs_dir).iterdir() if p.is_file() and p.suffix.lower() in READABLE)
    for path in paths:
        text = open(path, encoding="utf-8", newline="").read()       # newline="": keep positions exactly as on disk
        file_texts[path.name] = text
        chunks.extend(cut(path.name, text, tokenizer, size, overlap_ratio))
    check_chunks(chunks, tokenizer, file_texts)
    for i, c in enumerate(chunks):
        c["id"] = i                                   # position in the list; also breaks ties in search scores
    return chunks, file_texts
