from __future__ import annotations

from io import BytesIO
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from idea_graph.llm import OpenAICompatibleChatClient
from idea_graph.settings import OpenAICompatibleSettings


class _FakeResponse:
    def __init__(self, text: str) -> None:
        self.text = text

    def __enter__(self) -> "_FakeResponse":
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def read(self) -> bytes:
        return self.text.encode("utf-8")


class OpenAICompatibleChatClientTests(unittest.TestCase):
    def test_display_settings_hide_credentials_without_changing_requests(self) -> None:
        settings = OpenAICompatibleSettings.from_mapping({
            "base_url": "https://user:private-password@host.example:8123/v1?key=private-query#private-fragment",
            "api_key": "private-key",
            "model": "test-model",
            "extra_headers": {"X-Custom": "private-header"},
            "extra_body": {"provider": {"params": ["private-body"]}},
        })
        public = settings.sanitized_dict()
        self.assertEqual(public["base_url"], "https://host.example:8123/v1")
        self.assertEqual(public["model"], "test-model")
        self.assertNotIn("private-", json.dumps(public))
        self.assertNotIn("private-", repr(settings))
        self.assertEqual(settings.extra_headers["X-Custom"], "private-header")
        self.assertEqual(settings.extra_body["provider"], {"params": ["private-body"]})

    def test_http_errors_keep_status_and_provider_hint_without_echoing_input(self) -> None:
        settings = OpenAICompatibleSettings(
            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
            api_key="private-key",
            model="qwen3-8b",
        )
        error = HTTPError(
            settings.base_url, 400, "Bad request", {},
            BytesIO(b"private-key: parameter.enable_thinking must be set to false for non-streaming calls"),
        )
        with patch("idea_graph.llm.urlopen", side_effect=error):
            with self.assertRaises(RuntimeError) as caught:
                OpenAICompatibleChatClient(settings).create_chat_completion(
                    messages=[{"role": "user", "content": "test"}],
                )
        self.assertIn("400", str(caught.exception))
        self.assertIn("DashScope hint", str(caught.exception))
        self.assertNotIn("private-key", str(caught.exception))

    def test_dashscope_qwen3_disables_thinking_for_non_streaming_calls(self) -> None:
        settings = OpenAICompatibleSettings.from_mapping(
            {
                "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
                "api_key": "test-key",
                "model": "qwen3-8b",
                "provider": "dashscope",
                "reasoning_mode": "auto",
            }
        )
        client = OpenAICompatibleChatClient(settings)

        payload = client._build_payload(
            messages=[{"role": "user", "content": "hello"}],
            model=settings.model,
            temperature=0.2,
            max_tokens=128,
        )

        self.assertFalse(payload["enable_thinking"])

    def test_openai_payload_does_not_add_dashscope_thinking_toggle(self) -> None:
        settings = OpenAICompatibleSettings.from_mapping(
            {
                "base_url": "https://api.openai.com/v1",
                "api_key": "test-key",
                "model": "gpt-4o-mini",
                "provider": "openai",
            }
        )
        client = OpenAICompatibleChatClient(settings)

        payload = client._build_payload(
            messages=[{"role": "user", "content": "hello"}],
            model=settings.model,
            temperature=0.2,
            max_tokens=128,
        )

        self.assertNotIn("enable_thinking", payload)

    def test_dashscope_reasoning_on_fails_for_non_streaming_client(self) -> None:
        settings = OpenAICompatibleSettings.from_mapping(
            {
                "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
                "api_key": "test-key",
                "model": "qwen3-8b",
                "provider": "dashscope",
                "reasoning_mode": "on",
            }
        )
        client = OpenAICompatibleChatClient(settings)

        with self.assertRaisesRegex(ValueError, "non-streaming client"):
            client._build_payload(
                messages=[{"role": "user", "content": "hello"}],
                model=settings.model,
                temperature=0.2,
                max_tokens=128,
            )

    def test_dashscope_always_thinking_models_fail_early(self) -> None:
        settings = OpenAICompatibleSettings.from_mapping(
            {
                "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
                "api_key": "test-key",
                "model": "deepseek-r1",
                "provider": "dashscope",
                "reasoning_mode": "auto",
            }
        )
        client = OpenAICompatibleChatClient(settings)

        with self.assertRaisesRegex(ValueError, "always-thinking"):
            client._build_payload(
                messages=[{"role": "user", "content": "hello"}],
                model=settings.model,
                temperature=0.2,
                max_tokens=128,
            )

    def test_socket_timeout_is_retried_before_succeeding(self) -> None:
        settings = OpenAICompatibleSettings.from_mapping(
            {
                "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
                "api_key": "test-key",
                "model": "qwen3-8b",
                "provider": "dashscope",
                "max_retries": 2,
            }
        )
        client = OpenAICompatibleChatClient(settings)
        responses = [
            TimeoutError("read operation timed out"),
            _FakeResponse('{"choices":[{"message":{"content":"ok"}}]}'),
        ]

        def fake_urlopen(*args: object, **kwargs: object) -> _FakeResponse:
            response = responses.pop(0)
            if isinstance(response, BaseException):
                raise response
            return response

        with patch("idea_graph.llm.urlopen", side_effect=fake_urlopen):
            result = client.create_chat_completion(
                messages=[{"role": "user", "content": "hello"}],
            )

        self.assertEqual(result.content, "ok")
        self.assertEqual(len(responses), 0)

    def test_socket_timeout_after_retries_is_wrapped_as_runtime_error(self) -> None:
        settings = OpenAICompatibleSettings.from_mapping(
            {
                "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
                "api_key": "test-key",
                "model": "qwen3-8b",
                "provider": "dashscope",
                "max_retries": 1,
            }
        )
        client = OpenAICompatibleChatClient(settings)

        with patch("idea_graph.llm.urlopen", side_effect=TimeoutError("read operation timed out")):
            with self.assertRaisesRegex(RuntimeError, "timed out"):
                client.create_chat_completion(
                    messages=[{"role": "user", "content": "hello"}],
                )


if __name__ == "__main__":
    unittest.main()
