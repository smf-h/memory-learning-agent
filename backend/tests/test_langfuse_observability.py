import os
import sys
import types
import unittest
from contextlib import contextmanager
from unittest.mock import patch

from app.observability.langfuse_client import LangfuseTracer, get_langfuse_tracer


class FakeLangfuseObservation:
    def __init__(self):
        self.events = []
        self.updates = []

    def create_event(self, name, metadata=None):
        self.events.append({"name": name, "metadata": metadata})

    def update(self, output=None, metadata=None):
        self.updates.append({"output": output, "metadata": metadata})


class FakeLangfuseClient:
    def __init__(self):
        self.observations = []
        self.events = []
        self.flushed = False

    @contextmanager
    def start_as_current_observation(self, name, as_type="span", metadata=None):
        observation = FakeLangfuseObservation()
        self.observations.append(
            {"name": name, "as_type": as_type, "metadata": metadata, "observation": observation}
        )
        yield observation

    def create_event(self, name, metadata=None):
        self.events.append({"name": name, "metadata": metadata})

    def flush(self):
        self.flushed = True


class FakeLangfuseSdkClient(FakeLangfuseClient):
    def __init__(self, public_key, secret_key, host):
        super().__init__()
        self.public_key = public_key
        self.secret_key = secret_key
        self.host = host


class LangfuseObservabilityTest(unittest.TestCase):
    def test_missing_env_returns_noop_tracer(self):
        old_values = {
            name: os.environ.pop(name, None)
            for name in [
                "LANGFUSE_PUBLIC_KEY",
                "LANGFUSE_SECRET_KEY",
                "LANGFUSE_BASE_URL",
                "LANGFUSE_HOST",
            ]
        }
        try:
            tracer = get_langfuse_tracer()
            tracer.event("searchMemory", {"query": "React"})
            with tracer.span("chat", {"message": "hello"}) as span:
                span.event("nested", {"ok": True})
        finally:
            for name, value in old_values.items():
                if value is not None:
                    os.environ[name] = value

    def test_langfuse_tracer_creates_observations_and_events(self):
        client = FakeLangfuseClient()
        tracer = LangfuseTracer(client)

        tracer.event("top", {"ok": True})
        with tracer.span("chat", {"message": "hello"}) as span:
            span.event("nested", {"step": 1})
            span.update(output={"reply": "hi"}, metadata={"done": True})
        tracer.flush()

        self.assertTrue(tracer.enabled)
        self.assertEqual(client.events[0]["name"], "top")
        self.assertEqual(client.observations[0]["name"], "chat")
        observation = client.observations[0]["observation"]
        self.assertEqual(observation.events[0]["name"], "nested")
        self.assertEqual(observation.updates[0]["output"], {"reply": "hi"})
        self.assertTrue(client.flushed)

    def test_langfuse_base_url_config_creates_sdk_client(self):
        fake_module = types.SimpleNamespace(Langfuse=FakeLangfuseSdkClient)
        env = {
            "LANGFUSE_PUBLIC_KEY": "pk-test",
            "LANGFUSE_SECRET_KEY": "sk-test",
            "LANGFUSE_BASE_URL": "https://us.cloud.langfuse.com",
        }

        with patch.dict(os.environ, env, clear=True), patch.dict(
            sys.modules, {"langfuse": fake_module}
        ):
            tracer = get_langfuse_tracer()

        self.assertTrue(tracer.enabled)
        self.assertEqual(tracer.client.host, "https://us.cloud.langfuse.com")


if __name__ == "__main__":
    unittest.main()
