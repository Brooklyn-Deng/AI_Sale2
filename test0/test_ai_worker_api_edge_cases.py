import requests

from ai_chat_manager import AIWorker


class FakeResponse:
    def __init__(self, status_code=200, payload=None, json_error=None):
        self.status_code = status_code
        self._payload = payload if payload is not None else {}
        self._json_error = json_error

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"status={self.status_code}")

    def json(self):
        if self._json_error is not None:
            raise self._json_error
        return self._payload


def _build_worker(api_key="test-key"):
    return AIWorker(
        api_key=api_key,
        base_url="https://api.deepseek.com/v1/chat/completions",
        products=[],
        query="test",
        request_id=1,
        system_prompt="system",
    )


def test_call_api_fails_when_choices_empty(monkeypatch):
    worker = _build_worker()

    def fake_post(*_args, **_kwargs):
        return FakeResponse(status_code=200, payload={"choices": []})

    monkeypatch.setattr("ai_chat_manager.requests.post", fake_post)
    text = worker._call_deepseek_api()
    assert text.startswith("❌")
    assert "API" in text


def test_call_api_fails_when_content_missing(monkeypatch):
    worker = _build_worker()

    def fake_post(*_args, **_kwargs):
        return FakeResponse(status_code=200, payload={"choices": [{"message": {}}]})

    monkeypatch.setattr("ai_chat_manager.requests.post", fake_post)
    text = worker._call_deepseek_api()
    assert text.startswith("❌")
    assert "content" in text


def test_call_api_handles_invalid_json(monkeypatch):
    worker = _build_worker()

    def fake_post(*_args, **_kwargs):
        return FakeResponse(status_code=200, json_error=ValueError("bad json"))

    monkeypatch.setattr("ai_chat_manager.requests.post", fake_post)
    text = worker._call_deepseek_api()
    assert text.startswith("❌")
    assert "bad json" in text


def test_call_api_requires_valid_api_key():
    worker = _build_worker(api_key="your_deepseek_api_key_here")
    text = worker._call_deepseek_api()
    assert text.startswith("❌")
    assert "DeepSeek API" in text
