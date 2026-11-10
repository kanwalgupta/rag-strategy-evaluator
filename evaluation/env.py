# API keys come from the environment, or from the git-ignored .env file in the project folder when there is one.
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_env(path=ROOT / ".env"):
    """Add the KEY=value lines of .env to the environment; a variable that is already set wins. A missing file is fine
    (in Docker the keys are passed with -e). Quotes around a value are dropped, so KEY="sk-..." works."""
    if not path.exists():
        return
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))
