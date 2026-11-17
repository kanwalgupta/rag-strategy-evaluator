# Tests for the config file (evaluation/config.py): defaults, paths, unknown settings, bad values, and writing a config
# back in the same format. Every test writes its own small config into a temporary folder.
import ast
from pathlib import Path

import pytest

from evaluation import config as cfg

ROOT = Path(__file__).resolve().parent.parent


def write(tmp_path, text, docs=True):
    """A config file in tmp_path, with a documents folder holding one .md file unless docs=False."""
    if docs:
        (tmp_path / "docs").mkdir(exist_ok=True)
        (tmp_path / "docs" / "a.md").write_text("# A\n\nSome text.\n", encoding="utf-8")
    path = tmp_path / "my.toml"
    path.write_text(text, encoding="utf-8")
    return path


def problem(tmp_path, text):
    """The ConfigError message a config gives."""
    with pytest.raises(cfg.ConfigError) as e:
        cfg.load(write(tmp_path, text))
    return str(e.value)


def test_only_the_documents_folder_is_needed_and_every_other_setting_gets_its_default(tmp_path):
    s = cfg.load(write(tmp_path, '[corpus]\ndocuments = "docs"\n'))
    assert s["corpus"]["documents"] == str((tmp_path / "docs").resolve())
    assert s["corpus"]["name"] == "docs"                                  # "" = the folder's name
    assert s["corpus"]["questions"] == "" and s["corpus"]["split"] == "dev"
    assert s["search"]["chunkings"] == ["size-500", "size-200", "structure"]
    assert s["search"]["budget_tokens"] == 2000 and s["search"]["ks"] == [1, 3, 5, 10]
    assert s["judge"]["runs"] == 1 and s["judge"]["repeat_share"] == 0.10 and s["judge"]["repeat_bar"] == 0.90
    assert s["generator"]["prompt"] == str(ROOT / "prompts" / "answer_v1.txt")   # a default path points into the repo
    assert s["report"]["results_folder"] == str(ROOT / "results")


def test_a_relative_path_is_read_from_the_config_files_folder(tmp_path):
    (tmp_path / "q.jsonl").write_text("", encoding="utf-8")
    s = cfg.load(write(tmp_path, '[corpus]\ndocuments = "docs"\nquestions = "q.jsonl"\n[report]\nresults_folder = "out"\n'))
    assert s["corpus"]["questions"] == str((tmp_path / "q.jsonl").resolve())
    assert s["report"]["results_folder"] == str((tmp_path / "out").resolve())


def test_a_set_value_replaces_the_default_and_ks_are_sorted(tmp_path):
    s = cfg.load(write(tmp_path, '[corpus]\ndocuments = "docs"\nname = "hr"\nsplit = "holdout"\n'
                                 '[search]\nchunkings = ["structure"]\nmethods = ["BM25"]\nks = [10, 1]\nbudget_tokens = 500\n'))
    assert (s["corpus"]["name"], s["corpus"]["split"]) == ("hr", "holdout")
    assert s["search"]["chunkings"] == ["structure"] and s["search"]["methods"] == ["BM25"]
    assert s["search"]["ks"] == [1, 10] and s["search"]["budget_tokens"] == 500


def test_an_unknown_setting_or_section_stops_with_its_name(tmp_path):
    msg = problem(tmp_path, '[corpus]\ndocuments = "docs"\nquestion = "q.jsonl"\n[serach]\nks = [1]\n')
    assert "corpus.question" in msg and "serach" in msg and "config.example.toml" in msg


def test_a_setting_outside_any_section_is_unknown(tmp_path):
    assert "documents" in problem(tmp_path, 'documents = "docs"\n')


def test_the_documents_folder_is_required_and_must_hold_a_readable_file(tmp_path):
    assert "corpus.documents is required" in problem(tmp_path, '[search]\nks = [1]\n')
    assert "no such folder" in problem(tmp_path, '[corpus]\ndocuments = "nowhere"\n')
    (tmp_path / "pdfs").mkdir()
    (tmp_path / "pdfs" / "a.pdf").write_bytes(b"%PDF")
    assert "no .md or .txt file" in problem(tmp_path, '[corpus]\ndocuments = "pdfs"\n')


def test_a_named_questions_file_must_exist(tmp_path):
    assert "corpus.questions: no such file" in problem(tmp_path, '[corpus]\ndocuments = "docs"\nquestions = "q.jsonl"\n')


@pytest.mark.parametrize("line, words", [
    ('[corpus]\nsplit = "test"', "corpus.split"),
    ('[corpus]\nname = "my docs"', "corpus.name"),
    ('[search]\nchunkings = ["size-800"]', "search.chunkings"),
    ('[search]\nchunkings = []', "search.chunkings"),
    ('[search]\nmethods = ["BM25", "BM25"]', "search.methods"),
    ('[search]\nmethods = ["random"]', "never a candidate"),
    ('[search]\nbudget_tokens = 0', "search.budget_tokens"),
    ('[search]\nbudget_tokens = "2000"', "search.budget_tokens"),
    ('[search]\nks = [0, 5]', "search.ks"),
    ('[search]\nks = [5, 5]', "search.ks"),
    ('[search]\nks = [51]', "search.ks"),
    ('[search]\nembedding_model = "text-embedding-3-small"', "only BAAI/bge-small-en-v1.5"),
    ('[search]\nbudget_tokenizer = ""', "search.budget_tokenizer must not be empty"),
    ('[search]\nmethods = ["rerank", "rerank"]', "search.methods"),
    ('[search]\nmethods = ["re-rank"]', "search.methods"),
    ('[search]\nrerank_model = "BAAI/bge-reranker-large"', "search.rerank_model and search.rerank_revision"),
    ('[search]\nrerank_model = "BAAI/bge-reranker-v2-m3"', "pinned pairs"),    # v2-m3 with the base model's revision
    ('[search]\nrerank_revision = "main"', "search.rerank_revision"),
    ('[search]\nrerank_model = ["BAAI/bge-reranker-v2-m3"]', "search.rerank_model"),
    ('[search]\nrerank_candidates = 0', "search.rerank_candidates"),
    ('[search]\nrerank_candidates = 51', "search.rerank_candidates"),
    ('[search]\nrerank_candidates = 2.5', "search.rerank_candidates"),
    ('[search]\nrerank_candidates = true', "search.rerank_candidates"),
    ('[generator]\nmodel = 4', "generator.model must be text"),
    ('[generator]\nprompt = "missing.txt"', "generator.prompt: no such file"),
    ('[judge]\nrepeat_share = 0', "judge.repeat_share"),
    ('[judge]\nrepeat_share = 1.5', "judge.repeat_share"),
    ('[judge]\nrepeat_bar = true', "judge.repeat_bar"),
    ('[judge]\nruns = 2', "judge.runs"),                              # even: one against one has no majority
    ('[judge]\nruns = 0', "judge.runs"),
    ('[judge]\nruns = 4', "judge.runs"),
    ('[judge]\nruns = true', "judge.runs"),
    ('[judge]\nruns = "3"', "judge.runs"),
    ('[judge]\naudience = " "', "judge.audience must not be empty"),
    ('[spending]\nbudget_usd = -1', "spending.budget_usd"),
    ('[spending]\nbudget_usd = nan', "spending.budget_usd"),             # not a number: no budget gate could hold
    ('[spending]\nbudget_usd = "5"', "spending.budget_usd"),
    ('[question_writer]\nwriter = " "', "question_writer.writer must not be empty"),
    ('[report]\nspeed_wins_times = 0.5', "report.speed_wins_times"),      # "half as fast" would let a slower setup win
    ('[report]\nspeed_wins_times = "2"', "report.speed_wins_times"),
    ('[report]\nspeed_wins_ms = -1', "report.speed_wins_ms"),
    ('[report]\nspeed_wins_ms = true', "report.speed_wins_ms"),
])
def test_a_bad_value_stops_with_a_message_naming_the_setting(tmp_path, line, words):
    text = line.replace("[corpus]\n", '[corpus]\ndocuments = "docs"\n') if line.startswith("[corpus]") else \
        f'[corpus]\ndocuments = "docs"\n{line}\n'
    assert words in problem(tmp_path, text + "\n")


def test_every_problem_is_listed_at_once(tmp_path):
    msg = problem(tmp_path, '[corpus]\ndocuments = "docs"\nsplit = "x"\n[judge]\nruns = 2\n')
    assert "corpus.split" in msg and "judge.runs" in msg


@pytest.mark.parametrize("old", ['mode = "fast"', "full_runs = 3"])
def test_the_renamed_judge_settings_name_their_new_name(tmp_path, old):
    msg = problem(tmp_path, f'[corpus]\ndocuments = "docs"\n[judge]\n{old}\n')
    assert "unknown setting" in msg and "renamed: now judge.runs" in msg


def test_judge_runs_one_or_an_odd_number_of_three_or_more(tmp_path):
    assert [n for n in range(-1, 8) if cfg.valid_runs(n)] == [1, 3, 5, 7]
    assert not cfg.valid_runs(True) and not cfg.valid_runs(3.0)
    assert cfg.load(write(tmp_path, '[corpus]\ndocuments = "docs"\n[judge]\nruns = 3\n'))["judge"]["runs"] == 3


def test_broken_toml_and_a_missing_file_give_a_message_not_a_traceback(tmp_path):
    assert "not valid TOML" in problem(tmp_path, '[corpus\ndocuments = "docs"\n')
    with pytest.raises(cfg.ConfigError, match="not found"):
        cfg.load(tmp_path / "none.toml")


def test_default_name_is_the_folder_name_made_safe_for_a_folder():
    assert cfg.default_name("C:/x/My Docs") == "My-Docs"
    assert cfg.default_name("/x/__") == "d__"
    assert cfg.default_name("/x/***") == "documents"


def test_toml_value_writes_text_numbers_lists_and_windows_paths_as_toml_reads_them():
    import tomllib
    for v in ["plain", 'quote " and \\ backslash', "émoji 🎉", 2000, 0.1, True, ["a", "b"], [1, 3]]:
        assert tomllib.loads(f"x = {cfg.toml_value(v)}")["x"] == v
    assert cfg.toml_value("C:\\Users\\me\\docs") == '"C:/Users/me/docs"'


def test_a_written_config_reads_back_to_the_same_settings(tmp_path):
    s = cfg.load(write(tmp_path, '[corpus]\ndocuments = "docs"\nname = "hr"\n[search]\nmethods = ["hybrid"]\n'))
    text = cfg.to_toml(s, header=["first line", "", "second"], notes={("search", "methods"): "recommended"})
    assert text.startswith("# first line\n#\n# second\n\n[corpus]\n")
    assert 'methods = ["hybrid"]    # recommended' in text
    again = tmp_path / "again.toml"
    again.write_text(text, encoding="utf-8")
    assert cfg.load(again) == s


def test_a_config_saved_with_a_byte_order_mark_loads(tmp_path):
    """Windows PowerShell 5.1 (Set-Content / Out-File -Encoding utf8) and Notepad's 'UTF-8 with BOM' start the file with
    a byte order mark; TOML itself then fails with 'Invalid statement (at line 1, column 1)'."""
    path = write(tmp_path, "")
    path.write_bytes(b"\xef\xbb\xbf" + b'[corpus]\ndocuments = "docs"\n')
    assert cfg.load(path)["corpus"]["name"] == "docs"


def test_an_unlimited_budget_reads_back(tmp_path):
    """TOML spells an unlimited number `inf`; the config accepts it, so the winning-configuration file must write it so
    that it reads back (JSON's spelling, Infinity, is not TOML)."""
    s = cfg.load(write(tmp_path, '[corpus]\ndocuments = "docs"\n[spending]\nbudget_usd = inf\n'))
    again = tmp_path / "again.toml"
    again.write_text(cfg.to_toml(s), encoding="utf-8")
    assert cfg.load(again)["spending"]["budget_usd"] == float("inf")


def test_the_example_config_loads_and_names_every_setting():
    example = ROOT / "config.example.toml"
    s = cfg.load(example)
    assert s["corpus"]["documents"] == str(ROOT / "evaluation" / "fastapi" / "docs")
    raw = cfg.read(example)
    assert {sec: set(keys) for sec, keys in raw.items()} == {sec: set(keys) for sec, keys in cfg.DEFAULTS.items()}


# --- the defaults stay equal to the module constants they stand for (read from the source, no paid library imported) ---
def constant(module, name):
    """A top-level constant of a module file: its value, or for a path built as ROOT / "folder" / "file", that path."""
    tree = ast.parse((ROOT / module).read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                names = [t.id for t in target.elts] if isinstance(target, ast.Tuple) else [getattr(target, "id", None)]
                if name in names:
                    value = node.value.elts[names.index(name)] if isinstance(target, ast.Tuple) else node.value
                    if isinstance(value, ast.BinOp):              # ROOT / "prompts" / "x.txt"
                        parts = sorted((c for c in ast.walk(value) if isinstance(c, ast.Constant)), key=lambda c: c.col_offset)
                        return str(ROOT.joinpath(*[c.value for c in parts]))
                    return ast.literal_eval(value)
    raise LookupError(f"{name} not in {module}")


@pytest.mark.parametrize("section, key, module, name", [
    ("search", "embedding_model", "evaluation/chunker.py", "MODEL"),
    ("search", "embedding_revision", "evaluation/chunker.py", "MODEL_REVISION"),
    ("search", "budget_tokenizer", "evaluation/tokens.py", "GENERATOR"),
    ("search", "budget_tokens", "evaluation/run.py", "BUDGET"),
    ("search", "ks", "evaluation/run.py", "KS"),
    ("search", "methods", "evaluation/run.py", "METHODS"),
    ("search", "rerank_model", "evaluation/search.py", "RERANK_MODEL"),
    ("search", "rerank_revision", "evaluation/search.py", "RERANK_REVISION"),
    ("search", "rerank_candidates", "evaluation/search.py", "RERANK_CANDIDATES"),
    ("generator", "model", "evaluation/answers.py", "MODEL"),
    ("generator", "prompt", "evaluation/answers.py", "PROMPT"),
    ("judge", "model", "evaluation/answer_scores.py", "JUDGE"),
    ("judge", "faithful_prompt", "evaluation/judge.py", "FAITHFUL_PROMPT"),
    ("judge", "correct_prompt", "evaluation/judge.py", "CORRECT_PROMPT"),
    ("judge", "repeat_share", "evaluation/answer_scores.py", "REPEAT_SHARE"),
    ("judge", "repeat_bar", "evaluation/answer_scores.py", "REPEAT_BAR"),
    ("judge", "runs", "evaluation/answer_scores.py", "JUDGE_RUNS"),
    ("question_writer", "reader", "evaluation/writer/generate.py", "READER"),
    ("question_writer", "writer", "evaluation/writer/generate.py", "WRITER"),
    ("question_writer", "key_judge", "evaluation/writer/mark.py", "JUDGE"),
    ("question_writer", "key_reader", "evaluation/writer/mark.py", "SMALL"),
    ("question_writer", "final_check", "evaluation/writer/final_check.py", "MODEL"),
    ("question_writer", "section_embedder", "evaluation/writer/compose.py", "EMBEDDER"),
    ("question_writer", "pool_judge", "evaluation/pool.py", "JUDGE"),
])
def test_a_default_equals_the_constant_it_stands_for(section, key, module, name):
    assert cfg.DEFAULTS[section][key] == constant(module, name)


def test_the_names_the_config_allows_are_the_built_ones():
    from evaluation import parse, run, search
    assert cfg.CHUNKINGS == list(run.CHUNKINGS) == cfg.DEFAULTS["search"]["chunkings"]
    assert cfg.METHODS == run.METHODS and "rerank" in cfg.METHODS
    assert cfg.RERANK_MODELS == search.RERANK_MODELS
    assert cfg.READABLE == parse.READABLE and cfg.LIST_LENGTH == search.LIST_LENGTH
