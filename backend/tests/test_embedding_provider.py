import os
import unittest

from app.memory.embedding import (
    AlibabaCompatibleEmbeddingProvider,
    FakeEmbeddingProvider,
    get_embedding_provider_from_env,
)


class EmbeddingProviderTest(unittest.IsolatedAsyncioTestCase):
    async def test_fake_embedding_provider_returns_deterministic_vectors(self):
        provider = FakeEmbeddingProvider(dimensions=4)

        first = await provider.embed("React useEffect")
        second = await provider.embed("React useEffect")
        other = await provider.embed("JavaScript closure")

        self.assertEqual(first, second)
        self.assertEqual(len(first), 4)
        self.assertNotEqual(first, other)

    def test_missing_env_disables_real_embedding_provider(self):
        old_values = {
            name: os.environ.pop(name, None)
            for name in ["EMBEDDING_BASE_URL", "EMBEDDING_API_KEY", "EMBEDDING_MODEL"]
        }
        try:
            self.assertIsNone(get_embedding_provider_from_env())
        finally:
            for name, value in old_values.items():
                if value is not None:
                    os.environ[name] = value

    async def test_malformed_embedding_response_fails_fast(self):
        provider = AlibabaCompatibleEmbeddingProvider(
            base_url="https://example.invalid",
            api_key="test-key",
            model="test-model",
        )

        with self.assertRaises(ValueError):
            provider.parse_embedding_response({"data": []})


if __name__ == "__main__":
    unittest.main()
