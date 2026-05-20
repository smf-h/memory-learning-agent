import unittest

from app.memory.rerank import rrf_rerank


class RerankTest(unittest.TestCase):
    def test_rrf_merges_result_sets_and_applies_source_weight(self):
        bm25_results = [
            {
                "memoryId": "profile_weakness",
                "source": "profile",
                "content": "用户对 useEffect 依赖数组不稳定。",
                "score": 4,
                "bm25Rank": 1,
            },
            {
                "memoryId": "conversation_turn",
                "source": "conversation",
                "content": "user: 我提到过 React。",
                "score": 4,
                "bm25Rank": 2,
            },
        ]
        vector_results = [
            {
                "memoryId": "conversation_turn",
                "source": "conversation",
                "content": "user: 我提到过 React。",
                "score": 4,
                "vectorScore": 0.99,
            },
            {
                "memoryId": "profile_weakness",
                "source": "profile",
                "content": "用户对 useEffect 依赖数组不稳定。",
                "score": 4,
                "vectorScore": 0.95,
            },
        ]

        ranked = rrf_rerank(
            {"bm25": bm25_results, "vector": vector_results},
            top_k=2,
        )

        self.assertEqual(len(ranked), 2)
        self.assertEqual(ranked[0]["memoryId"], "profile_weakness")
        self.assertEqual(ranked[0]["retrieval"]["bm25Rank"], 1)
        self.assertEqual(ranked[0]["retrieval"]["vectorRank"], 2)
        self.assertGreater(ranked[0]["retrieval"]["finalScore"], ranked[1]["retrieval"]["finalScore"])


if __name__ == "__main__":
    unittest.main()
