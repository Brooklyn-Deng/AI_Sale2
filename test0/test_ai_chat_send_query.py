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
        self.args = args
        self.kwargs = kwargs
        self.result_ready = DummySignal()
        self.finished = DummySignal()
        self._running = True
        self.cancel_called = False
        self.wait_called = False
        self.started = False

    def isRunning(self):
        return self._running

    def cancel(self):
        self.cancel_called = True
        self._running = False

    def wait(self, _ms):
        self.wait_called = True
        return True

    def start(self):
        self.started = True

    def deleteLater(self):
        return None


def test_send_query_emits_error_for_empty_input(manager):
    got = []
    manager.response_received.connect(got.append)
    manager.send_query("   ")
    assert got
    assert "请输入有效" in got[-1]


def test_send_query_builds_thread_with_profile_prompt(manager, monkeypatch):
    monkeypatch.setattr(mod, "AIWorker", DummyThread)
    manager.current_customer_profile = "客户ID：u001\n最爱商品：可乐(3次)"
    manager._update_system_prompt()

    loading = []
    manager.loading_changed.connect(loading.append)
    manager.send_query("推荐夜宵")

    assert isinstance(manager.thread, DummyThread)
    assert manager.thread.started is True
    assert loading and loading[-1] is True
    assert manager.thread.kwargs["query"] == "推荐夜宵"
    assert "客户ID：u001" in manager.thread.kwargs["system_prompt"]


def test_send_query_cancels_old_running_thread(manager, monkeypatch):
    monkeypatch.setattr(mod, "AIWorker", DummyThread)
    old = DummyThread()
    manager.thread = old
    manager.send_query("新问题")
    assert old.cancel_called is True
    assert old.wait_called is True
    assert isinstance(manager.thread, DummyThread)


def test_on_result_ready_ignores_outdated_request(manager):
    received = []
    loading = []
    manager.response_received.connect(received.append)
    manager.loading_changed.connect(loading.append)

    manager._active_request_id = 10
    manager._on_result_ready(9, "old")
    assert not received

    manager._on_result_ready(10, "new")
    assert received == ["new"]
    assert loading and loading[-1] is False
