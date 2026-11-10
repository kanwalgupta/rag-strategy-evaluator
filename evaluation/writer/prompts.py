# The question writer's prompts are versioned files in prompts/ (DECISIONS section 4), as the answer step's are: the code keeps
# each file's path, and a changed prompt gets a new file, never an edit. This reads a file and fills its {name} slots. Every file
# ends with one newline that is not part of the prompt. tests/test_prompt_files.py checks that a model receives exactly the text
# the code sent before the prompts were moved out of it.
import re
from pathlib import Path

FOLDER = Path(__file__).resolve().parent.parent.parent / "prompts"
SLOT = re.compile(r"\{(\w+)\}")
_texts = {}                                           # file name -> its prompt text; read once per run


def text(path):
    """A prompt file's text, exactly as sent. Read as bytes, so a CR in the file is an error rather than quietly dropped."""
    path = Path(path)
    if path.name not in _texts:
        raw = path.read_bytes().decode("utf-8")
        if "\r" in raw or not raw.endswith("\n"):
            raise ValueError(f"{path.name}: a prompt file has LF line endings and ends with one newline")
        _texts[path.name] = raw[:-1]
    return _texts[path.name]


def fill(path, **values):
    """The prompt with each {name} slot replaced by its value, in one pass, so a value holding braces is never filled again.
    Braces that are not a slot stay as written. Every slot must be given, and every value must have a slot."""
    template = text(path)
    slots = set(SLOT.findall(template))
    if slots != set(values):
        raise KeyError(f"{Path(path).name}: slots {sorted(slots)}, values given {sorted(values)}")
    return SLOT.sub(lambda m: format(values[m.group(1)]), template)


def table(path):
    """A file of 'name: text' lines, one per line, as {name: text} in file order."""
    return dict(line.split(": ", 1) for line in text(path).split("\n"))


def choice(path):
    """A JEV question: its instructions, a blank line, then one 'answer: meaning' line per answer. Returns the keyword
    arguments of typesafe_sdk's Choice."""
    head, rest = text(path).split("\n\n", 1)
    return {"instructions": head, "criteria": dict(line.split(": ", 1) for line in rest.split("\n"))}


def loaded():
    """The prompt files this run has read, for its trace and results."""
    return sorted(_texts)
