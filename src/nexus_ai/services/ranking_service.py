
from collections import defaultdict


class RankingService:
    """Combine rankings from multiple retrieval systems using RRF."""

    def __init__(self, rrf_k: int = 60):
        self.rrf_k = rrf_k

    def reciprocal_rank_fusion(
        self,
        ranked_lists: list[list[dict]],
        limit: int = 10,
    ) -> list[dict]:

        scores = defaultdict(float)
        documents = {}

        for ranked_list in ranked_lists:
            for rank, result in enumerate(ranked_list, start=1):
                chunk_id = result["chunk_id"]

                scores[chunk_id] += 1 / (self.rrf_k + rank)

                documents[chunk_id] = result

        ranked_ids = sorted(
            scores,
            key=lambda chunk_id: scores[chunk_id],
            reverse=True,
        )

        fused_results = []

        for chunk_id in ranked_ids[:limit]:
            result = dict(documents[chunk_id])

            result["rrf_score"] = scores[chunk_id]

            fused_results.append(result)

        return fused_results
