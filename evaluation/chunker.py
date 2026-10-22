# The chunker: cuts each document into pieces of a fixed number of tokens, keeping each piece's exact
# character positions in the file, so the grader can compare them with the answer positions.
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
    """Cut one file's text into chunks of `size` tokens; the last chunk may be shorter.

    Returns a list of {"doc", "start", "end", "text"} where text == the file's text[start:end] exactly.
    Each chunk starts `size - overlap` tokens after the previous one (500 - 50 = 450).
    """
    overlap = round(size * overlap_ratio)
    step = size - overlap
    offsets = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
    n = len(offsets)                                  # number of tokens in the file
    chunks = []
    first = 0                                         # index of the first token of the current chunk
    while first < n:
        last = min(first + size, n) - 1               # index of the last token of the current chunk
        start = offsets[first][0]                     # character where the first token begins
        end = offsets[last][1]                        # character where the last token ends
        chunks.append({"doc": doc, "start": start, "end": end, "text": text[start:end]})
        if last == n - 1:                             # this chunk reached the end of the file
            break
        first += step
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


def chunk_corpus(docs_dir, tokenizer, size=500, overlap_ratio=0.10):
    """Chunk every .txt file in docs_dir (sorted by name, so the order is the same every run) and check them."""
    file_texts = {}
    chunks = []
    for path in sorted(Path(docs_dir).glob("*.txt")):
        text = open(path, encoding="utf-8", newline="").read()       # newline="": keep positions exactly as on disk
        file_texts[path.name] = text
        chunks.extend(chunk_text(path.name, text, tokenizer, size, overlap_ratio))
    check_chunks(chunks, tokenizer, file_texts)
    for i, c in enumerate(chunks):
        c["id"] = i                                   # position in the list; also breaks ties in search scores
    return chunks, file_texts
