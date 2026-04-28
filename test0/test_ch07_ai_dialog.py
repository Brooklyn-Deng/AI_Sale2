import ai_chat_manager as mod


class DummySignal:
    def __init__(self):
        self._slots = []

    def connect(self, fn):
        self._slots.append(fn)

    def emit(self, *args, **kwargs):
        for fn in self._slots:
            fn(*args, **kwargs)


class DummyThread:
    def __init__(self, *args, **kwargs):
        self.kwargs = kwargs
        self.result_ready = DummySignal()
        self.finished = DummySignal()
        self._running = True
        self.started = False

    def isRunning(self):
        return self._running

    def cancel(self):
        self._running = False

    def wait(self, _ms):
        return True

    def start(self):
        self.started = True

    def deleteLater(self):
        return None


def test_ch07_empty_input_is_rejected(manager):
    got = []
    manager.response_received.connect(got.append)
    manager.send_query("   ")
    assert got
    assert "请输入有效" in got[-1]


def test_ch07_prompt_contains_customer_profile(manager, monkeypatch):
    monkeypatch.setattr(mod, "AIWorker", DummyThread)
    manager.current_customer_profile = "客户ID：vip-01"
    manager._update_system_prompt()
    manager.send_query("推荐夜宵")
    assert "客户ID：vip-01" in manager.thread.kwargs["system_prompt"]
    assert manager.thread.started is True

