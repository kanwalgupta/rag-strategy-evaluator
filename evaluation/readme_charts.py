# The README's two charts, as standalone SVG files (site/charts/). Every number is read from the results folders with
# evaluation.site's readers, the same ones the results page uses; none is typed in here.
#   python -m evaluation.readme_charts --search results/<run>_dev --answers results/<run>_answer_scores
# (1) search.svg: per FastAPI question group, the recommended setup against keyword search (BM25, 500-token chunks),
#     with the paired-bootstrap range of the gap. (2) answers.svg: good answers (faithful and correct) per setup.
import argparse
from pathlib import Path

from evaluation import site
from evaluation.run import ROOT

STYLE = """<style>
svg{--bg:#fcfcfb;--fg:#0b0b0b;--muted:#52514e;--line:#dcdbd5;--best:#2a78d6;--tied:#9fc2ee;--worse:#b8b7b0}
@media (prefers-color-scheme:dark){svg{--bg:#1a1a19;--fg:#f0efec;--muted:#c3c2b7;--line:#3a3a37;--best:#3987e5;--tied:#2d4f7a;--worse:#5c5b56}}
text{font-family:system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
.bg{fill:var(--bg)}.grid{stroke:var(--line);stroke-width:1}
.title{fill:var(--fg);font-size:15px;font-weight:600}.sub{fill:var(--muted);font-size:12px}
.lbl{fill:var(--fg);font-size:12px}.val{fill:var(--muted);font-size:12px}.tick{fill:var(--muted);font-size:11px}
.best{fill:var(--best)}.tied{fill:var(--tied)}.worse{fill:var(--worse)}
</style>"""

BASELINE = ("size-500", "BM25")
GROUP_SHORT = {"FastAPI hand-written": "My questions (by hand)", "FastAPI llm-written": "LLM-written, hand-checked",
               "tool-written": "Written by this tool"}


def bar(x, y, w, h, cls):
    """A bar square at the baseline, rounded (up to 4px) at its data end."""
    w = max(w, 1)
    r = min(4, w / 2, h / 2)
    return (f'<path class="{cls}" d="M{x},{y}h{w - r:.2f}a{r:.2f},{r:.2f} 0 0 1 {r:.2f},{r:.2f}v{h - 2 * r:.2f}'
            f'a{r:.2f},{r:.2f} 0 0 1 {-r:.2f},{r:.2f}h{-(w - r):.2f}z"/>')


def svg(width, height, title, body):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
            f'role="img" aria-label="{site.esc(title)}"><title>{site.esc(title)}</title>{STYLE}'
            f'<rect class="bg" width="{width}" height="{height}" rx="6"/>{"".join(body)}</svg>\n')


def axis(left, plot_w, top, bottom):
    out = []
    for tick in (0, 0.25, 0.5, 0.75, 1):
        x = left + tick * plot_w
        out.append(f'<line class="grid" x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{bottom}"/>')
        out.append(f'<text class="tick" x="{x:.1f}" y="{top - 6}" text-anchor="middle">{tick:.0%}</text>')
    return out


def search_rows(run):
    """Per FastAPI question group: (title, n, recommended setup, baseline setup). Grading-check corpora are left out."""
    rows = []
    for g in run["groups"]:
        best = next((s for s in g["setups"] if s["recommended"]), None)
        base = next((s for s in g["setups"] if (s["chunking"], s["method"]) == BASELINE), None)
        if best and base and best is not base:
            rows.append((GROUP_SHORT.get(g["group"], g["group"]), g["n"], best, base))
    return rows


def search_chart(run):
    rows = search_rows(run)
    width, left, right, top = 720, 230, 70, 74
    plot_w = width - left - right
    block = 78
    height = top + block * len(rows) + 48
    title = "Which search finds the answer: best setup vs keyword search"
    body = [f'<text class="title" x="16" y="24">{title}</text>',
            '<text class="sub" x="16" y="42">Share of questions whose answer is in the first 2,000 tokens returned. '
            'FastAPI docs, dev questions.</text>']
    body += axis(left, plot_w, top - 8, top + block * len(rows) - 10)
    for i, (name, n, best, base) in enumerate(rows):
        y = top + i * block
        body.append(f'<text class="lbl" x="16" y="{y + 14}">{site.esc(name)}</text>')
        body.append(f'<text class="val" x="16" y="{y + 30}">{n} questions</text>')
        for j, (s, cls) in enumerate(((best, "best"), (base, "worse"))):
            yy = y + j * 24
            w = s["budget"] * plot_w
            body.append(bar(left, yy, w, 18, cls))
            label = f'{site.pct(s["budget"])}  {site.short_name(s["chunking"], s["method"])}'
            body.append(f'<text class="lbl" x="{left + w + 6:.1f}" y="{yy + 13}">{site.esc(label)}</text>')
        gap = ("keyword search has the best score" if base["gap"] <= 0 else
               f'keyword search {base["gap"] * 100:.0f} points behind the best score (95% range '
               f'{base["gap_low"] * 100:+.0f} to {base["gap_high"] * 100:+.0f}): '
               f'{"clearly worse" if not base["tied"] else "could be luck"}')
        body.append(f'<text class="val" x="{left}" y="{y + 62}">{site.esc(gap)}</text>')
    body.append(f'<text class="sub" x="16" y="{height - 30}">Blue: the recommended setup. Gray: keyword search (BM25), '
                '500-token chunks.</text>')
    body.append(f'<text class="sub" x="16" y="{height - 12}">Source: {site.esc(run["label"])}/recommendation.csv</text>')
    return svg(width, height, title, body)


def answers_chart(a):
    table = a["tables"][None]
    gaps = {g["setup"]: g for g in a["gaps"]}
    rows = sorted(table, key=lambda s: -(s["good"] or 0))
    width, left, right, top, row_h = 720, 190, 150, 74, 28
    plot_w = width - left - right
    height = top + row_h * len(rows) + 56
    title = "How good the written answers are, per setup"
    body = [f'<text class="title" x="16" y="24">{title}</text>',
            f'<text class="sub" x="16" y="42">Share of answers that are faithful and correct. {a["judged"]} answers '
            f'({len(rows)} setups x {table[0]["answers"]} FastAPI dev questions), graded by an LLM judge.</text>']
    body += axis(left, plot_w, top - 8, top + row_h * len(rows) - 4)
    for i, s in enumerate(rows):
        y = top + i * row_h
        g = gaps.get(s["setup"])
        kind, note = ("best", "best") if s["setup"] == a["best"] else \
            ("worse", "clearly worse") if g and g["clearly_worse"] else ("tied", "could be luck")
        w = (s["good"] or 0) * plot_w
        body.append(f'<text class="lbl" x="16" y="{y + 14}">{site.esc(site.short_name(*site.split_setup(s["setup"])))}</text>')
        body.append(bar(left, y + 1, w, 18, kind))
        body.append(f'<text class="lbl" x="{left + w + 6:.1f}" y="{y + 15}">{site.pct(s["good"])}  '
                    f'<tspan class="val">{note}</tspan></text>')
    body.append(f'<text class="sub" x="16" y="{height - 30}">"Could be luck" / "clearly worse": the 95% paired bootstrap '
                'range of the gap to the best does / does not include 0.</text>')
    body.append(f'<text class="sub" x="16" y="{height - 12}">Source: {site.esc(a["label"])}/verdicts.jsonl</text>')
    return svg(width, height, title, body)


def main():
    ap = argparse.ArgumentParser(description="Write the README's two charts as SVG files.")
    ap.add_argument("--search", required=True, help="a search run folder (python -m evaluation.run)")
    ap.add_argument("--answers", required=True, help="an answer-scores folder (evaluation.answer_scores)")
    ap.add_argument("--out", default=str(ROOT / "site" / "charts"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "search.svg").write_text(search_chart(site.read_search(args.search)), encoding="utf-8", newline="\n")
    (out / "answers.svg").write_text(answers_chart(site.read_answers(args.answers)), encoding="utf-8", newline="\n")
    print(f"Wrote {out / 'search.svg'} and {out / 'answers.svg'}")


if __name__ == "__main__":
    main()
