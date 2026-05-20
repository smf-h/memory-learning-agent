from pathlib import Path

from dotenv import load_dotenv


def load_environment(env_file: Path | None = None) -> None:
    resolved_env_file = env_file or Path(__file__).resolve().parents[1] / ".env"
    load_dotenv(resolved_env_file, override=False)
