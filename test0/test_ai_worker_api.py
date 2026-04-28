import requests

from ai_chat_manager import AIWorker


class FakeResponse:
    def __init__(self, status_code=200, payload=None):
        self.status_code = status_code
        self._payload = payload if payload is not None else {}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"status={self.status_code}")

    def json(self):
        return self._payload


def build_worker():
    return AIWorker(
        api_key="test-key",
        base_url="https://api.deepseek.com/v1/chat/completions",
        products=[],
        query="推荐可乐",
        request_id=1,
        system_prompt="system",
    )


def test_call_api_success(monkeypatch):
    worker = build_worker()

    def fake_post(*_args, **_kwargs):
        return FakeResponse(
            status_code=200,
            payload={"choices": [{"message": {"content": "推荐：可乐"}}]},
        )

    monkeypatch.setattr("ai_chat_manager.requests.post", fake_post)
    text = worker._call_deepseek_api()
    assert text == "推荐：可乐"


def test_call_api_status_mapping(monkeypatch):
    worker = build_worker()

    def fake_post_401(*_args, **_kwargs):
        return FakeResponse(status_code=401)

    monkeypatch.setattr("ai_chat_manager.requests.post", fake_post_401)
    assert "密钥验证失败" in worker._call_deepseek_api()

    def fake_post_402(*_args, **_kwargs):
        return FakeResponse(status_code=402)

    monkeypatch.setattr("ai_chat_manager.requests.post", fake_post_402)
    assert "余额不足" in worker._call_deepseek_api()

    def fake_post_404(*_args, **_kwargs):
        return FakeResponse(status_code=404)

    monkeypatch.setattr("ai_chat_manager.requests.post", fake_post_404)
    assert "端点不存在" in worker._call_deepseek_api()

    def fake_post_500(*_args, **_kwargs):
        return FakeResponse(status_code=500)

    monkeypatch.setattr("ai_chat_manager.requests.post", fake_post_500)
    assert "服务器错误" in worker._call_deepseek_api()


def test_call_api_network_errors(monkeypatch):
    worker = build_worker()

    def raise_conn(*_args, **_kwargs):
        raise requests.exceptions.ConnectionError("down")

    monkeypatch.setattr("ai_chat_manager.requests.post", raise_conn)
    assert "无法连接" in worker._call_deepseek_api()

    def raise_timeout(*_args, **_kwargs):
        raise requests.exceptions.Timeout("slow")

    monkeypatch.setattr("ai_chat_manager.requests.post", raise_timeout)
    assert "请求超时" in worker._call_deepseek_api()
