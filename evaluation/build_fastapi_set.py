# Builds the FastAPI corpus from the FastAPI docs (MIT licence) at one pinned commit, so a rebuild gives the same files.
#   python evaluation/build_fastapi_set.py
# Pages: the tutorial and advanced sections of the English docs, plus the top-level pages where FastAPI explains itself
# (TOP_LEVEL; release notes, contributor and translation pages left out). DECISIONS 2026-10-24.
# What changes from the raw pages, and why:
#   - include lines {* ../../docs_src/x.py ln[a:b] title["..."] *} are replaced by that file's code (only lines a..b if
#     given), as a reader sees it on the website; hl[...] only highlights lines on screen and is dropped
#   - tab groups (//// tab | ...) show alternative versions of the same code: only the first tab is kept, so an answer
#     doesn't appear twice
#   - heading anchor ids like { #query-parameters } are removed: readers never see them
#   - boxes (/// tip ... ///) and HTML are kept as they are
import re
import subprocess
from pathlib import Path

REPO = "https://github.com/fastapi/fastapi.git"
COMMIT = "7a0a3f0b286c6c865cf4398ea0e957a87b8bffa4"          # 2026-10-23
SECTIONS = ["tutorial", "advanced"]
TOP_LEVEL = ["index", "features", "alternatives", "history-design-future", "benchmarks", "python-types", "async",
             "fastapi-cli", "editor-support", "project-generation", "virtual-environments", "environment-variables"]
ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / ".cache" / "fastapi_src"                       # git-ignored
OUT = ROOT / "evaluation" / "fastapi" / "docs"

INCLUDE = re.compile(r"^(\s*)\{\*\s*(\S+)(.*?)\*\}\s*$")
INCLUDE_RAW = re.compile(r"^(\s*)\{!\s*(\S+)\s*!\}\s*$")     # {!../../docs_src/x.html!}: a whole file, shown as-is
LANGUAGE = {".py": "python", ".html": "html", ".css": "css", ".js": "javascript", ".json": "json"}
ANCHOR = re.compile(r"\s*\{ #[^}]+\}")


def fetch():
    """Sparse, shallow checkout of docs/en/docs and docs_src at COMMIT."""
    if not (CACHE / ".git").exists():
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "init", "-q", str(CACHE)], check=True)
        subprocess.run(["git", "-C", str(CACHE), "remote", "add", "origin", REPO], check=True)
        subprocess.run(["git", "-C", str(CACHE), "sparse-checkout", "set", "docs/en/docs", "docs_src", "LICENSE"], check=True)
    subprocess.run(["git", "-C", str(CACHE), "fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", COMMIT], check=True)
    subprocess.run(["git", "-C", str(CACHE), "checkout", "-q", COMMIT], check=True)


def line_ranges(spec, n):
    """ln[16:19] or ln[1,5:8] -> 1-based inclusive line numbers."""
    keep = []
    for part in spec.split(","):
        a, _, b = part.partition(":")
        keep += list(range(int(a), int(b or a) + 1))
    return [i for i in keep if 1 <= i <= n]


def insert_code(indent, path, options):
    src = (CACHE / "docs" / "en" / path).resolve()             # FastAPI resolves include paths from docs/en
    lines = src.read_text(encoding="utf-8").splitlines()
    ln = re.search(r"\bln\[([^\]]+)\]", options)
    if ln:
        lines = [lines[i - 1] for i in line_ranges(ln.group(1), len(lines))]
    title = re.search(r'\btitle\["([^"]+)"\]', options)
    fence = "```python" + (f' title="{title.group(1)}"' if title else "")
    return [indent + fence] + [indent + l if l else "" for l in lines] + [indent + "```"]


def convert(text):
    out = []
    in_tab_group = False                                      # inside a run of tabs, after the first one
    in_tab = skip = False
    in_fence = False                                          # inside a ``` code block of the page itself
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("```") and not (skip and in_tab):
            in_fence = not in_fence
        if s.startswith("//// tab"):                          # a tab opens
            skip = in_tab_group                               # keep only the first tab of a group
            in_tab = True
            continue
        if in_tab and s == "////":                            # the tab closes; a following tab joins the group
            in_tab = False
            in_tab_group = True
            continue
        if in_tab_group and not in_tab and s:                 # first real line after the group ends it
            in_tab_group = False
        if skip and in_tab:
            continue
        m = INCLUDE.match(line)
        if m:
            out += insert_code(m.group(1), m.group(2), m.group(3))
            continue
        m = INCLUDE_RAW.match(line)
        if m:
            indent, path = m.group(1), m.group(2)
            src = (CACHE / "docs" / "en" / path).resolve()
            code = [indent + l if l else "" for l in src.read_text(encoding="utf-8").splitlines()]
            # the page may already have opened a fence around the include (```jinja then {!...!}): add no second fence,
            # or the parser closes the block at the inner one and reads the rest as prose (found by the 2026-10-24 review)
            out += code if in_fence else [indent + "```" + LANGUAGE.get(src.suffix, "")] + code + [indent + "```"]
            continue
        out.append(ANCHOR.sub("", line) if s.startswith("#") else line)
    return "\n".join(out).rstrip("\n") + "\n"


def main():
    fetch()
    OUT.mkdir(parents=True, exist_ok=True)
    docs = CACHE / "docs" / "en" / "docs"
    n = 0
    pages = [docs / f"{p}.md" for p in TOP_LEVEL] + [p for s in SECTIONS for p in sorted((docs / s).rglob("*.md"))]
    for page in pages:
        name = "__".join(page.relative_to(docs).with_suffix("").parts) + ".md"       # tutorial__query-params.md
        (OUT / name).write_text(convert(page.read_text(encoding="utf-8")), encoding="utf-8", newline="\n")
        n += 1
    (OUT.parent / "LICENSE").write_bytes((CACHE / "LICENSE").read_bytes())   # MIT: keep FastAPI's copyright notice
    print(f"{n} pages written to {OUT.relative_to(ROOT)} (FastAPI commit {COMMIT[:7]})")


if __name__ == "__main__":
    main()
