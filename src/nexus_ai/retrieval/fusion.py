"""Combine rankings from multiple retrieval systems using Reciprocal Rank Fusion."""

from collections import defaultdict


class RankingService:
    def __init__(self, rrf_k: int = 60):
        self.rrf_k = rrf_k

    def reciprocal_rank_fusion(
        self,
        ranked_lists: list[list[tuple[str, float]]],
        limit: int = 10,
    ) -> list[tuple[str, float]]:
        """Each list holds (id, score), best first. Only ranks matter, not raw scores."""
        scores: dict[str, float] = defaultdict(float)
        for ranked in ranked_lists:
            for rank, (item_id, _) in enumerate(ranked, start=1):
                scores[item_id] += 1 / (self.rrf_k + rank)
        return sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:limit]
