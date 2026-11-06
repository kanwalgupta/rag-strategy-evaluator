# A trace of every model call and of what the code did with each reply (Kanwal, DECISIONS 2026-11-05): causes are found by
# reading it, not by guessing and paying for reruns. One JSON line per event, one file per run, under the corpus's
# generated/traces/ (git-ignored). Off until start() is called, so tests and imports write nothing.
#   filter a trace:  python -m evaluation.writer.trace <file> [words that must appear, e.g. a question or a file name]
import json
import sys
import threading
import time
from pathlib import Path

_lock = threading.Lock()
_path = None
PROJECT = str(Path(__file__).resolve().parent.parent.parent)       # only the project's own functions name a check
HELPERS = {"ask", "span_at", "agenerate", "jev_bands", "help_scores", "jev_many", "timed", "wrapper"}


def start(work, command):
    """Begin this run's trace file; returns its path."""
    global _path
    _path = Path(work) / "traces" / f"{time.strftime('%Y-%m-%d_%H%M%S')}_{command}.jsonl"
    _path.parent.mkdir(parents=True, exist_ok=True)
    return _path


def stop():
    global _path
    _path = None


def caller(depth=2):
    """The named checks that asked, nearest first: project functions only, helpers skipped. A function run in a thread pool
    keeps its outer name in its qualified name ('find_copies.<locals>.judge' -> find_copies), so threaded calls stay named."""
    names, f = [], sys._getframe(depth)
    while f and len(names) < 3:
        code = f.f_code
        if code.co_filename.startswith(PROJECT) and ".venv" not in code.co_filename and code.co_filename != __file__:
            name = code.co_qualname.split(".<locals>")[0]
            if name.split(".")[-1] not in HELPERS and name not in names:
                names.append(name)
        f = f.f_back
    return " < ".join(names)


def record(event, **fields):
    """One line: when, which check, what happened. Never raises: a trace must not break a run."""
    if _path is None:
        return
    line = {"t": time.strftime("%H:%M:%S"), "event": event, "check": caller(), **fields}
    try:
        text = json.dumps(line, ensure_ascii=False, default=str)
        with _lock, open(_path, "a", encoding="utf-8") as f:
            f.write(text + "\n")
    except Exception:
        pass


def reply_of(parsed):
    """A parsed reply as plain data."""
    if parsed is None:
        return None
    return parsed.model_dump() if hasattr(parsed, "model_dump") else parsed


def main():
    path, words = Path(sys.argv[1]), [w.lower() for w in sys.argv[2:]]
    for line in open(path, encoding="utf-8"):
        if all(w in line.lower() for w in words):
            print(line.rstrip())


if __name__ == "__main__":
    main()
