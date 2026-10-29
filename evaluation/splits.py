# The dev/holdout split rule (GRADING_RULES section 2), kept in code so every split can be checked and reproduced.
import random

HOLDOUT_SHARE = 0.3
SEED = 42

# FastAPI questions come in batches; each batch is split on its own, so adding questions later never moves an earlier
# question between dev and holdout. Groups inside a batch: who wrote the question (hand-written / llm-written).
FASTAPI_BATCHES = [(1, 100), (101, 107)]          # fa-001..fa-100 (2026-10-24), fa-101..fa-107 exact-term (2026-10-24)


def assign_splits(rows, holdout_share=HOLDOUT_SHARE, seed=SEED):
    """rows = [(id, group)]. In each group, a seeded shuffle of the sorted ids puts the first 30% (rounded, at least 1)
    into the holdout. Same ids in -> same split out, so the holdout can't drift or be hand-picked. (The same rule as
    build_squad_set.assign_splits, where the SQuAD groups are source + answerable/unanswerable.)"""
    by_group = {}
    for rid, grp in rows:
        by_group.setdefault(grp, []).append(rid)
    split = {}
    for grp, ids in sorted(by_group.items()):
        ids = sorted(ids)
        random.Random(seed).shuffle(ids)
        k = max(1, round(holdout_share * len(ids))) if len(ids) > 1 else 0
        for j, rid in enumerate(ids):
            split[rid] = "holdout" if j < k else "dev"
    return split


def fastapi_splits(rows):
    """The expected split of every FastAPI question: each batch split separately, grouped by who wrote it."""
    out = {}
    for first, last in FASTAPI_BATCHES:
        batch = [(r["id"], r["source"]) for r in rows if first <= int(r["id"][3:]) <= last]
        out.update(assign_splits(batch))
    return out
