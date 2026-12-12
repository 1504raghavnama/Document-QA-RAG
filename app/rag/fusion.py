"""Reciprocal Rank Fusion: merge several ranked lists into one."""


def reciprocal_rank_fusion(rankings: list[list[str]], k: int = 60) -> list[str]:
    """Combine ranked id lists; items ranked high in any list rise to the top.

    score(id) = sum over lists of 1 / (k + rank). k=60 is the value from the
    original RRF paper and dampens the influence of any single list.
    """
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    # Stable tie-break: keep first-seen order for equal scores
    return sorted(scores, key=lambda item: scores[item], reverse=True)
