import os
from contextlib import contextmanager
from typing import Any


class NoopSpan:
    def event(self, name: str, metadata: dict[str, Any] | None = None) -> None:
        del name, metadata

    def update(self, output: Any | None = None, metadata: dict[str, Any] | None = None) -> None:
        del output, metadata

    def flush(self) -> None:
        return None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        return False


class NoopTracer:
    enabled = False

    @contextmanager
    def span(self, name: str, metadata: dict[str, Any] | None = None):
        del name, metadata
        yield NoopSpan()

    def event(self, name: str, metadata: dict[str, Any] | None = None) -> None:
        del name, metadata


class LangfuseSpan:
    def __init__(self, observation):
        self.observation = observation

    def event(self, name: str, metadata: dict[str, Any] | None = None) -> None:
        self.observation.create_event(name=name, metadata=metadata or {})

    def update(self, output: Any | None = None, metadata: dict[str, Any] | None = None) -> None:
        self.observation.update(output=output, metadata=metadata or {})


class LangfuseTracer(NoopTracer):
    enabled = True

    def __init__(self, client):
        self.client = client

    @contextmanager
    def span(self, name: str, metadata: dict[str, Any] | None = None):
        with self.client.start_as_current_observation(
            name=name,
            as_type="span",
            metadata=metadata or {},
        ) as observation:
            yield LangfuseSpan(observation)

    def event(self, name: str, metadata: dict[str, Any] | None = None) -> None:
        self.client.create_event(name=name, metadata=metadata or {})

    def flush(self) -> None:
        self.client.flush()


def get_langfuse_tracer():
    public_key = os.getenv("LANGFUSE_PUBLIC_KEY")
    secret_key = os.getenv("LANGFUSE_SECRET_KEY")
    base_url = os.getenv("LANGFUSE_BASE_URL") or os.getenv("LANGFUSE_HOST")
    if not public_key or not secret_key or not base_url:
        return NoopTracer()

    try:
        from langfuse import Langfuse

        return LangfuseTracer(
            Langfuse(
                public_key=public_key,
                secret_key=secret_key,
                host=base_url,
            )
        )
    except Exception:
        return NoopTracer()
