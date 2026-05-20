import os
import tempfile
import unittest
from pathlib import Path

from app.config import load_environment


class ConfigTest(unittest.TestCase):
    def test_load_environment_reads_env_file_without_overriding_existing_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / ".env"
            env_file.write_text(
                "\n".join(
                    [
                        "AI_BASE_URL=https://example.test/v1",
                        "AI_API_KEY=file-api-key",
                        "AI_MODEL=file-model",
                    ]
                ),
                encoding="utf-8",
            )
            old_base_url = os.environ.pop("AI_BASE_URL", None)
            old_api_key = os.environ.get("AI_API_KEY")
            os.environ["AI_API_KEY"] = "existing-api-key"
            old_model = os.environ.pop("AI_MODEL", None)

            try:
                load_environment(env_file)

                self.assertEqual(os.environ["AI_BASE_URL"], "https://example.test/v1")
                self.assertEqual(os.environ["AI_API_KEY"], "existing-api-key")
                self.assertEqual(os.environ["AI_MODEL"], "file-model")
            finally:
                if old_base_url is None:
                    os.environ.pop("AI_BASE_URL", None)
                else:
                    os.environ["AI_BASE_URL"] = old_base_url

                if old_api_key is None:
                    os.environ.pop("AI_API_KEY", None)
                else:
                    os.environ["AI_API_KEY"] = old_api_key

                if old_model is None:
                    os.environ.pop("AI_MODEL", None)
                else:
                    os.environ["AI_MODEL"] = old_model


if __name__ == "__main__":
    unittest.main()
