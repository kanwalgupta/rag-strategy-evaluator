# The project in one box: the Python version and exact libraries of requirements.txt, CPU only, with the pinned search
# model and the token counter's file downloaded at build time, so a run needs no setup (Marina's timeline, DECISIONS 2026-11-08).
#   docker build -t rag-eval .
#   docker run --rm rag-eval                                   tests, question checks and a small SQuAD run (what CI runs)
#   docker run --rm rag-eval python -m evaluation.run          the full search comparison on the dev questions (its
#                                                              rerank method downloads its re-ranker model, about 1 GB, at run time)
# No API key is ever copied in (.dockerignore); the paid answer step runs only where a key is given at run time.
FROM python:3.12-slim

WORKDIR /app
ENV PYTHONIOENCODING=utf-8 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/app/.cache/huggingface \
    TIKTOKEN_CACHE_DIR=/app/.cache/tiktoken

COPY requirements.txt .
# torch from its CPU-only index first (the default wheel carries GPU libraries, several GB), then everything else pinned
RUN pip install --index-url https://download.pytorch.org/whl/cpu "torch==$(sed -n 's/^torch==\([^ ]*\).*/\1/p' requirements.txt)" \
 && pip install -r requirements.txt

COPY evaluation/chunker.py evaluation/tokens.py evaluation/
RUN python -c "from evaluation.chunker import load_tokenizer, MODEL, MODEL_REVISION; load_tokenizer(); \
from sentence_transformers import SentenceTransformer; SentenceTransformer(MODEL, revision=MODEL_REVISION, device='cpu'); \
from evaluation.tokens import GeneratorTokens; GeneratorTokens()"

COPY . .
CMD ["sh", "ci/check.sh"]
