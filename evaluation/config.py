# The config file (DECISIONS section 1, "Models"; the Nov 10 product basics): one TOML file names a user's documents folder,
# their questions file and every setting of a run, so the tool works on any documents without editing code.
#   python -m evaluation.run --config my_config.toml
# `load` reads the file, fills every missing setting with today's value, and stops with a plain message on an unknown
# setting or a bad value. `to_toml` writes settings back in the same format (the winning-configuration file uses it).
# Read with the standard library's tomllib: no new dependency. Every model constant at the top of a module has a setting
# here whose default is that constant's value (tests/test_config.py checks they stay equal).
import json
import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
READABLE = (".txt", ".md")                            # the same as evaluation/parse.py; kept here so this file loads fast

# Every setting with its default. A path default points inside this repo; a path in a config file is read from the
# config file's own folder. The search and report settings drive `python -m evaluation.run` (fast mode, free); the
# generator, judge and spending settings drive its full mode (`--mode full`: answers and the judge, paid); the
# question-writer settings are loaded and checked here, and wired into the writer later.
DEFAULTS = {
    "corpus": {
        "name": "",                                   # "" = the documents folder's name
        "documents": "",                              # required: a folder of .md / .txt files
        "questions": "",                              # "" = none yet; the run then says how to get some
        "split": "dev",
    },
    "search": {
        "chunkings": ["size-500", "size-200", "structure"],
        "methods": ["random", "BM25", "bge-small", "hybrid", "rerank"],
        "budget_tokens": 2000,
        "ks": [1, 3, 5, 10],
        "embedding_model": "BAAI/bge-small-en-v1.5",
        "embedding_revision": "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
        "budget_tokenizer": "gpt-4o-mini",
        "rerank_model": "BAAI/bge-reranker-base",
        "rerank_revision": "2cfc18c9415c912f9d8155881c133215df768a70",
        "rerank_candidates": 20,
    },
    "report": {
        "pick_group": "",                             # "" = all answerable questions together (DECISIONS 2026-11-09)
        "results_folder": str(ROOT / "results"),
        "use_pooled": True,                           # grade with <questions>_pooled.jsonl when it matches (evaluation/pool.py)
        "speed_wins_times": 2,                        # speed decides a tie when the faster setup is this many times faster
        "speed_wins_ms": 500,                         #   and saves at least this many ms per question (DECISIONS 2026-11-10)
    },
    "generator": {
        "model": "gpt-4o-mini-2024-07-18",
        "prompt": str(ROOT / "prompts" / "answer_v1.txt"),
    },
    "judge": {
        "model": "gemini-4-argon",
        "faithful_prompt": str(ROOT / "prompts" / "judge_faithful_v1.txt"),
        "correct_prompt": str(ROOT / "prompts" / "judge_correct_v2.txt"),
        "audience": "a general reader",               # who the documents are written for; the judge reads as them
        "runs": 1,                                    # judgments per answer: 1 (plus the repeat check) or 3 (majority)
        "repeat_share": 0.10,
        "repeat_bar": 0.90,
    },
    "spending": {
        "budget_usd": 0.0,
    },
    "question_writer": {
        "reader": "gpt-6-luna",
        "writer": "gpt-6.1-sol",
        "key_judge": "claude-sonnet-5-5",
        "key_reader": "claude-sonnet-5-5",
        "final_check": "gpt-6.1-sol",
        "section_embedder": "sentence-transformers/all-mpnet-base-v2",
        "pool_judge": "claude-sonnet-5-5",
    },
}
PATHS = {("corpus", "documents"), ("corpus", "questions"), ("report", "results_folder"), ("generator", "prompt"),
         ("judge", "faithful_prompt"), ("judge", "correct_prompt")}
CHUNKINGS = ["size-500", "size-200", "structure"]     # the built ones (evaluation/run.py CHUNKINGS)
METHODS = ["random", "BM25", "bge-small", "hybrid", "rerank"]   # the built ones (evaluation/run.py METHODS)
RERANK_MODELS = {"BAAI/bge-reranker-base": "2cfc18c9415c912f9d8155881c133215df768a70",    # the pinned ones
                 "BAAI/bge-reranker-v2-m3": "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"}   # (evaluation/search.py)
LIST_LENGTH = 50                                      # a search returns at most 50 chunks (evaluation/search.py)
SPLITS = ["dev", "holdout"]
RENAMED = {"judge.mode": "judge.runs (1 = one judgment per answer with the repeat check, 3 = three with a majority)",
           "judge.full_runs": "judge.runs"}                # 2026-11-09: "fast / full" now names the run's mode only


def valid_runs(n):
    """Judgments per answer: 1, or an odd number of 3 or more, so a majority always exists."""
    return isinstance(n, int) and not isinstance(n, bool) and (n == 1 or (n >= 3 and n % 2 == 1))


class ConfigError(ValueError):
    """A config file that can't be used, with a message a user can act on."""


def read(path):
    """The config file as nested dicts, or a ConfigError that says what is wrong with it."""
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"Config file not found: {path}")
    try:
        return tomllib.loads(path.read_text(encoding="utf-8-sig"))   # -sig: a byte order mark (Windows editors) is dropped
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"{path} is not valid TOML: {e}") from None


def unknown(raw):
    """Every section or setting the tool doesn't know, as "section" or "section.key": a typo must not be ignored."""
    out = []
    for section, values in raw.items():
        if section not in DEFAULTS:
            out.append(section)
        elif not isinstance(values, dict):
            out.append(f"{section} (must be a [{section}] section)")
        else:
            out += [f"{section}.{k}" + (f" (renamed: now {RENAMED[f'{section}.{k}']})" if f"{section}.{k}" in RENAMED else "")
                    for k in values if k not in DEFAULTS[section]]
    return out


def with_defaults(raw):
    """Every setting: the file's value where it has one, otherwise the default."""
    return {s: {k: raw.get(s, {}).get(k, v) for k, v in keys.items()} for s, keys in DEFAULTS.items()}


def resolve(settings, base):
    """Paths given in the file are read from the file's folder; defaults already point inside the repo. "" stays "" (not
    given)."""
    for section, key in PATHS:
        value = settings[section][key]
        if isinstance(value, str) and value:
            settings[section][key] = str((Path(base) / value).resolve())
    return settings


def _is_number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _names_from(value, allowed):
    return isinstance(value, list) and value and all(v in allowed for v in value) and len(set(value)) == len(value)


def problems(s):
    """Every bad value, as plain sentences. Checks types and allowed values, and that named files and folders exist."""
    out = []
    c, se, r, g, j = s["corpus"], s["search"], s["report"], s["generator"], s["judge"]
    for (section, key), value in [(k, s[k[0]][k[1]]) for k in sorted(PATHS)]:
        if not isinstance(value, str):
            out.append(f"{section}.{key} must be a text path in quotes")
    text = lambda section, key: isinstance(s[section][key], str) and s[section][key].strip()
    for section, keys in DEFAULTS.items():
        for key, default in keys.items():
            if isinstance(default, str) and (section, key) not in PATHS and not isinstance(s[section][key], str):
                out.append(f"{section}.{key} must be text in quotes")
    if isinstance(c["name"], str) and c["name"] and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", c["name"]):
        out.append("corpus.name may hold only letters, digits, '-', '_' and '.' (it names the results folder)")
    if isinstance(c["documents"], str):
        docs = Path(c["documents"]) if c["documents"] else None
        if docs is None:
            out.append("corpus.documents is required: the folder holding your .md / .txt documents")
        elif not docs.is_dir():
            out.append(f"corpus.documents: no such folder: {docs}")
        elif not any(p.is_file() and p.suffix.lower() in READABLE for p in docs.iterdir()):
            out.append(f"corpus.documents: no .md or .txt file in {docs}")
    if isinstance(c["questions"], str) and c["questions"] and not Path(c["questions"]).is_file():
        out.append(f"corpus.questions: no such file: {c['questions']}")
    if c["split"] not in SPLITS:
        out.append(f"corpus.split must be one of {SPLITS}, not {c['split']!r}")
    if not _names_from(se["chunkings"], CHUNKINGS):
        out.append(f"search.chunkings must be a list of different names from {CHUNKINGS}")
    if not _names_from(se["methods"], METHODS) or se["methods"] == ["random"]:
        out.append(f"search.methods must be a list of different names from {METHODS}, with at least one besides random "
                   "(random order is a ruler check, never a candidate)")
    if not (isinstance(se["budget_tokens"], int) and not isinstance(se["budget_tokens"], bool) and se["budget_tokens"] > 0):
        out.append("search.budget_tokens must be a whole number above 0")
    ks = se["ks"]
    if not (isinstance(ks, list) and ks and all(isinstance(k, int) and not isinstance(k, bool) and 1 <= k <= LIST_LENGTH
                                                for k in ks) and len(set(ks)) == len(ks)):
        out.append(f"search.ks must be a list of different whole numbers from 1 to {LIST_LENGTH}")
    if se["embedding_model"] != DEFAULTS["search"]["embedding_model"] or \
            se["embedding_revision"] != DEFAULTS["search"]["embedding_revision"]:
        out.append(f"search.embedding_model: only {DEFAULTS['search']['embedding_model']} at revision "
                   f"{DEFAULTS['search']['embedding_revision']} is built; a second embedding model is planned")
    if not (isinstance(se["rerank_model"], str) and RERANK_MODELS.get(se["rerank_model"]) == se["rerank_revision"]):
        out.append("search.rerank_model and search.rerank_revision must be one of the pinned pairs: "
                   + "; ".join(f"{m} at {r}" for m, r in RERANK_MODELS.items()))
    n = se["rerank_candidates"]
    if not (isinstance(n, int) and not isinstance(n, bool) and 1 <= n <= LIST_LENGTH):
        out.append(f"search.rerank_candidates must be a whole number from 1 to {LIST_LENGTH}")
    for section, key in [("search", "budget_tokenizer"), ("generator", "model"), ("judge", "model"), ("judge", "audience")] + \
                        [("question_writer", k) for k in DEFAULTS["question_writer"]]:
        if isinstance(s[section][key], str) and not text(section, key):
            out.append(f"{section}.{key} must not be empty")
    for section, key in [("generator", "prompt"), ("judge", "faithful_prompt"), ("judge", "correct_prompt")]:
        if isinstance(s[section][key], str) and not Path(s[section][key]).is_file():
            out.append(f"{section}.{key}: no such file: {s[section][key]}")
    if not isinstance(r["use_pooled"], bool):
        out.append("report.use_pooled must be true or false (without quotes)")
    if not (_is_number(r["speed_wins_times"]) and r["speed_wins_times"] >= 1):
        out.append("report.speed_wins_times must be a number of 1 or more (2 = twice as fast)")
    if not (_is_number(r["speed_wins_ms"]) and r["speed_wins_ms"] >= 0):
        out.append("report.speed_wins_ms must be a number of milliseconds, 0 or more")
    if not valid_runs(j["runs"]):
        out.append(f"judge.runs must be 1 (one judgment per answer, with the repeat check) or an odd whole number of 3 or "
                   f"more (the majority counts), not {j['runs']!r}")
    if not (_is_number(j["repeat_share"]) and 0 < j["repeat_share"] <= 1):
        out.append("judge.repeat_share must be a number above 0 and at most 1 (0.10 = one answer in ten judged twice)")
    if not (_is_number(j["repeat_bar"]) and 0 < j["repeat_bar"] <= 1):
        out.append("judge.repeat_bar must be a number above 0 and at most 1 (0.90 = 90% of repeats must match)")
    if not (_is_number(s["spending"]["budget_usd"]) and s["spending"]["budget_usd"] >= 0):
        out.append("spending.budget_usd must be a number of dollars, 0 or more")
    return out


def default_name(folder):
    """The documents folder's name, made safe for a results folder name: "My Docs" -> "My-Docs"."""
    name = re.sub(r"[^A-Za-z0-9_.-]+", "-", Path(folder).name).strip("-.") or "documents"
    return name if name[0].isalnum() else "d" + name


def load(path):
    """Read a config file and return every setting (nested dicts; paths as absolute text). Raises ConfigError with every
    problem found, so a user fixes them in one go."""
    raw = read(path)
    bad = unknown(raw)
    if bad:
        raise ConfigError(f"{path}: unknown setting(s): {', '.join(bad)}. Every setting is listed, with what it does, in "
                          "config.example.toml.")
    settings = resolve(with_defaults(raw), Path(path).resolve().parent)
    found = problems(settings)
    if found:
        raise ConfigError(f"{path}: " + ("\n  " if len(found) > 1 else "") + "\n  ".join(found))
    if not settings["corpus"]["name"]:
        settings["corpus"]["name"] = default_name(settings["corpus"]["documents"])
    settings["search"]["ks"] = sorted(settings["search"]["ks"])
    return settings


def toml_value(v):
    """One value in TOML. JSON's spelling of text, numbers, true / false and lists is also valid TOML."""
    if isinstance(v, Path):
        v = v.as_posix()
    if isinstance(v, str):
        v = v.replace("\\", "/") if re.match(r"^[A-Za-z]:\\", v) else v   # a Windows path: forward slashes read the same
    if isinstance(v, float) and v in (float("inf"), float("-inf")):
        return "inf" if v > 0 else "-inf"                 # JSON's Infinity is not TOML
    return json.dumps(v, ensure_ascii=False)


def to_toml(settings, header=(), notes=None):
    """Settings written in the config file's own format, so the result can be passed back with --config.
    header = comment lines at the top; notes = {(section, key): comment} written after that setting."""
    notes = notes or {}
    lines = [f"# {h}" if h else "#" for h in header]
    for section, keys in DEFAULTS.items():
        lines += ["", f"[{section}]"]
        for key in keys:
            note = notes.get((section, key))
            lines.append(f"{key} = {toml_value(settings[section][key])}" + (f"    # {note}" if note else ""))
    return "\n".join(lines).lstrip("\n") + "\n"
