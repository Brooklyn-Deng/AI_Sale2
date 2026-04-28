"""
核心高优先级测试用例。

这个文件对应 XMind 中最适合自动化、最适合面试展示的核心逻辑：
1. 七、AI推荐对话
   - API 异常状态码能否转成用户可理解的错误提示。
   - API 成功时能否正确解析回复内容。
   - 空输入是否被拦截。
   - 连续发送请求时，旧请求结果是否会被丢弃，只展示最新结果。
   - 是否能根据用户历史交易生成客户画像。
2. 三、人脸识别登录模块 / 一、启动与主入口
   - 识别成功后，管理员和普通用户是否进入不同窗口。
   - 首页登录/注册按钮是否只打开一个对应子窗口。
3. 四、管理员端 / 八、数据文件与持久化
   - 人脸库用户变化后，attendance.bin 考勤文件是否同步新增、更新、删除。

本文件的测试原则：
- 不启动真实 UI。
- 不调用真实网络。
- 不打开摄像头。
- 只测业务逻辑和数据结构，外部依赖用 fake/mock 替代。
"""

import importlib
import pickle
import sys
import types
from datetime import datetime, timedelta

import pytest

from ai_chat_manager import AIChatManager, AIWorker
from face_database import Face_data_show


class _FakeResponse:
    """模拟 requests.post 返回值，用来测试 AIWorker 的接口解析逻辑。"""

    def __init__(self, status_code=200, payload=None):
        self.status_code = status_code
        self._payload = payload if payload is not None else {}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise Exception(f"status={self.status_code}")

    def json(self):
        return self._payload


def _build_worker(api_key="test-key"):
    """创建一个 AIWorker；真实网络请求会在具体测试里被 monkeypatch 替换。"""

    return AIWorker(
        api_key=api_key,
        base_url="https://api.deepseek.com/v1/chat/completions",
        products=[],
        query="帮我推荐晚餐",
        request_id=1,
        system_prompt="system",
    )


@pytest.mark.parametrize(
    "status_code, expected_text",
    [
        (401, "API 密钥验证失败"),
        (402, "API 账户余额不足"),
        (404, "API 端点不存在"),
        (500, "服务器错误"),
    ],
)
def test_aiworker_http_error_mapping(monkeypatch, status_code, expected_text):
    """
    XMind 七、AI推荐对话 -> 外部接口异常。

    测试 401/402/404/500 等接口错误时，系统是否返回明确的中文提示。
    """

    worker = _build_worker()

    def fake_post(*_args, **_kwargs):
        # 替换真实 requests.post，避免测试依赖网络和真实 API Key。
        return _FakeResponse(status_code=status_code)

    monkeypatch.setattr("ai_chat_manager.requests.post", fake_post)
    text = worker._call_deepseek_api()
    assert text.startswith("❌")
    assert expected_text in text


def test_aiworker_success_parses_content(monkeypatch):
    """
    XMind 七、AI推荐对话 -> 基础对话。

    测试 API 返回标准 choices/message/content 时，系统是否正确取出 AI 回复文本。
    """

    worker = _build_worker()

    def fake_post(*_args, **_kwargs):
        return _FakeResponse(
            status_code=200,
            payload={"choices": [{"message": {"content": "推荐：可乐+薯片"}}]},
        )

    monkeypatch.setattr("ai_chat_manager.requests.post", fake_post)
    assert worker._call_deepseek_api() == "推荐：可乐+薯片"


def _write_tx(path, buyer_id, buy_time, total_price, details):
    """写入一条模拟交易 bin，供 AI 历史画像和交易加载测试使用。"""

    payload = {
        "buyer_info": {"user_id": str(buyer_id), "user_name": "张三", "user_type": "普通用户"},
        "transaction_summary": {
            "transaction_id": f"TR_{buyer_id}_{buy_time.strftime('%Y%m%d%H%M%S')}",
            "buy_time": buy_time.strftime("%Y-%m-%d %H:%M:%S"),
            "total_products": len(details),
            "total_price": total_price,
        },
        "transaction_details": details,
    }
    with open(path, "wb") as f:
        pickle.dump(payload, f)


def test_ai_manager_loads_and_sorts_customer_transactions(tmp_path):
    """
    XMind 七、AI推荐对话 -> 客户历史画像。

    测试点：
    1. 只加载当前 buyer_id 的交易。
    2. 损坏 bin 文件要跳过，不能影响正常记录。
    3. 交易记录按 buy_time 从新到旧排序。
    """

    tx_dir = tmp_path / "Transaction"
    tx_dir.mkdir()

    now = datetime(2026, 4, 12, 12, 0, 0)
    _write_tx(
        tx_dir / "a.bin",
        buyer_id="u001",
        buy_time=now - timedelta(days=1),
        total_price=20,
        details=[{"product_name": "薯片", "product_category": "零食", "buy_quantity": 1}],
    )
    _write_tx(
        tx_dir / "b.bin",
        buyer_id="u001",
        buy_time=now,
        total_price=30,
        details=[{"product_name": "可乐", "product_category": "饮料", "buy_quantity": 2}],
    )
    _write_tx(
        tx_dir / "other.bin",
        buyer_id="u002",
        buy_time=now,
        total_price=99,
        details=[{"product_name": "无关", "product_category": "其他", "buy_quantity": 1}],
    )
    with open(tx_dir / "broken.bin", "wb") as f:
        f.write(b"not-a-pickle")

    manager = AIChatManager(api_key="test-key")
    manager.transaction_dir = str(tx_dir)
    records = manager._load_customer_transactions("u001")

    assert len(records) == 2
    assert records[0]["transaction_summary"]["total_price"] == 30
    assert records[1]["transaction_summary"]["total_price"] == 20


def test_history_summary_contains_profile_fields(tmp_path):
    """
    XMind 七、AI推荐对话 -> 高频商品/偏好类别统计。

    测试生成的客户画像摘要是否包含客户 ID、历史样本数、最爱商品、偏好类别。
    """

    tx_dir = tmp_path / "Transaction"
    tx_dir.mkdir()

    now = datetime(2026, 4, 12, 12, 0, 0)
    for i in range(3):
        _write_tx(
            tx_dir / f"{i}.bin",
            buyer_id="u009",
            buy_time=now - timedelta(days=i),
            total_price=10 + i,
            details=[
                {"product_name": "薯片", "product_category": "零食", "buy_quantity": 1},
                {"product_name": "可乐", "product_category": "饮料", "buy_quantity": 2},
            ],
        )

    manager = AIChatManager(api_key="test-key")
    manager.transaction_dir = str(tx_dir)
    summary = manager._generate_history_summary("u009")

    assert "客户ID：u009" in summary
    assert "历史样本：最近3笔交易" in summary
    assert "最爱商品" in summary
    assert "偏好类别" in summary


def test_face_attendance_sync_add_update_and_drop_removed_user(tmp_path):
    """
    XMind 四、管理员端 -> 考勤管理。
    XMind 八、数据文件与持久化 -> 考勤数据文件。

    人脸库用户列表变化后，attendance.bin 应同步：
    1. 保留仍存在用户的签到状态。
    2. 更新用户姓名和身份。
    3. 新增新用户的未签到记录。
    4. 删除已不存在用户的考勤记录。
    """

    attendance_dir = tmp_path / "face_database" / "attendance"
    attendance_dir.mkdir(parents=True)
    attendance_file = attendance_dir / "attendance.bin"

    old_records = [
        {"user_id": "001", "name": "旧姓名", "cls": "旧班级", "is_arrived": "已签到", "arrival_time": "08:01"},
        {"user_id": "999", "name": "待删除", "cls": "无", "is_arrived": "未签到", "arrival_time": ""},
    ]
    with open(attendance_file, "wb") as f:
        pickle.dump(old_records, f)

    face_db = Face_data_show.__new__(Face_data_show)
    face_db.attendance_file = str(attendance_file)
    face_db.user_ids = ["001", "002"]
    face_db.names = ["新姓名", "李四"]
    face_db.classes = ["管理员", "普通用户"]

    face_db.sync_attendance_data()

    with open(attendance_file, "rb") as f:
        records = pickle.load(f)

    by_id = {r["user_id"]: r for r in records}
    assert set(by_id.keys()) == {"001", "002"}
    assert by_id["001"]["name"] == "新姓名"
    assert by_id["001"]["cls"] == "管理员"
    assert by_id["001"]["is_arrived"] == "已签到"
    assert by_id["002"]["is_arrived"] == "未签到"


def _install_main_stubs(monkeypatch):
    """
    给 main.py 安装最小依赖桩。

    main.py 导入时会依赖 PyQt 窗口、人脸识别窗口、管理员窗口、普通用户窗口。
    这里用 _FakeWindow 替代真实窗口，使测试只关注“路由逻辑”，不真正弹 UI。
    """

    class _FakeSignal:
        def __init__(self):
            self._slots = []

        def connect(self, fn):
            self._slots.append(fn)

    class _FakeScreenRect:
        def width(self):
            return 1920

        def height(self):
            return 1080

    class _FakeScreen:
        def availableGeometry(self):
            return _FakeScreenRect()

    class _FakeQApplication:
        @staticmethod
        def primaryScreen():
            return _FakeScreen()

    class _FakeWindow:
        """模拟登录、注册、管理员端、普通用户端等窗口对象。"""

        def __init__(self, *args, **kwargs):
            self.closed = _FakeSignal()
            # open_login_form 会访问 login_form.face_thread.recognize_success.connect。
            # 这里补出同名结构，避免启动真实人脸识别线程。
            self.face_thread = types.SimpleNamespace(recognize_success=_FakeSignal())
            self._visible = False

        def isVisible(self):
            return self._visible

        def frameGeometry(self):
            return _FakeScreenRect()

        def move(self, *_args):
            return None

        def show(self):
            self._visible = True

        def setWindowTitle(self, *_args):
            return None

    m_face_recog = types.ModuleType("face_recognition_logic")
    m_face_recog.FaceRecognitionWindow = _FakeWindow
    monkeypatch.setitem(sys.modules, "face_recognition_logic", m_face_recog)

    m_face_reg = types.ModuleType("face_registration_logic")
    m_face_reg.FaceRegistrationWindow = _FakeWindow
    monkeypatch.setitem(sys.modules, "face_registration_logic", m_face_reg)

    m_admin = types.ModuleType("sys_admin_logic")
    m_admin.FaceInfoAttendanceRegistration = _FakeWindow
    monkeypatch.setitem(sys.modules, "sys_admin_logic", m_admin)

    m_normal = types.ModuleType("sys_normal_logic")
    m_normal.NormalMainWindow = _FakeWindow
    monkeypatch.setitem(sys.modules, "sys_normal_logic", m_normal)

    ui_pkg = types.ModuleType("ui_py")
    monkeypatch.setitem(sys.modules, "ui_py", ui_pkg)

    m_ui_reg = types.ModuleType("ui_py.face_Registration")
    m_ui_reg.Ui_Registration = object
    monkeypatch.setitem(sys.modules, "ui_py.face_Registration", m_ui_reg)

    m_ui_normal = types.ModuleType("ui_py.sys_normal")
    m_ui_normal.Ui_MainWindow_normal = object
    monkeypatch.setitem(sys.modules, "ui_py.sys_normal", m_ui_normal)

    m_ui_admin = types.ModuleType("ui_py.sys_admin")
    m_ui_admin.Ui_MainWindow_admin = object
    monkeypatch.setitem(sys.modules, "ui_py.sys_admin", m_ui_admin)

    if "main" in sys.modules:
        del sys.modules["main"]

    main_mod = importlib.import_module("main")
    monkeypatch.setattr(main_mod, "QApplication", _FakeQApplication)
    monkeypatch.setattr(main_mod.QMessageBox, "information", lambda *args, **kwargs: None)
    return main_mod


def _make_login_window(main_mod):
    """构造一个不走 __init__ 的 MainLoginWindow，只挂测试 on_recognize_success 需要的属性。"""

    class _FakeLoginForm:
        def __init__(self):
            self.closed_called = False

        def close(self):
            self.closed_called = True

    win = main_mod.MainLoginWindow.__new__(main_mod.MainLoginWindow)
    win.sys_admin = None
    win.sys_normal = None
    win.login_form = _FakeLoginForm()
    win.hide_called = False
    win.hide = lambda: setattr(win, "hide_called", True)
    return win


def test_main_route_admin_and_normal_user(monkeypatch):
    """
    XMind 三、人脸识别登录模块 -> 角色分流。

    识别结果是管理员时进入管理员端；普通用户进入普通用户端。
    当前业务代码用 name == 王海希 判断管理员，所以测试按现有逻辑断言。
    """

    main_mod = _install_main_stubs(monkeypatch)

    admin_win = _make_login_window(main_mod)
    admin_win.on_recognize_success({"name": "王海希", "user_id": "001", "cls": "管理员"})
    assert admin_win.hide_called is True
    assert admin_win.login_form.closed_called is True
    assert admin_win.sys_admin is not None
    assert admin_win.sys_normal is None

    normal_win = _make_login_window(main_mod)
    normal_win.on_recognize_success({"name": "测试用户", "user_id": "009", "cls": "普通用户"})
    assert normal_win.hide_called is True
    assert normal_win.login_form.closed_called is True
    assert normal_win.sys_normal is not None
    assert normal_win.sys_admin is None


def test_main_entry_buttons_open_each_child_window_once(monkeypatch):
    """
    XMind 一、启动与主入口：
    首页 -> 登录/注册跳转成功，且重复点击不会重复打开多个同类窗口。
    """

    main_mod = _install_main_stubs(monkeypatch)
    win = main_mod.MainLoginWindow.__new__(main_mod.MainLoginWindow)
    win.login_form = None
    win.register_form = None
    win.sys_admin = None
    win.sys_normal = None

    win.open_login_form()
    first_login = win.login_form
    win.open_login_form()
    # 第二次点击后仍然是同一个窗口对象，说明没有重复打开多个登录页。
    assert win.login_form is first_login
    assert win.login_form.isVisible() is True

    win.open_register_form()
    first_register = win.register_form
    win.open_register_form()
    # 第二次点击后仍然是同一个窗口对象，说明没有重复打开多个注册页。
    assert win.register_form is first_register
    assert win.register_form.isVisible() is True


def test_ai_manager_empty_query_emits_validation_without_worker():
    """
    XMind 七、AI推荐对话：
    空输入禁止发送，且不启动后台请求线程。
    """

    manager = AIChatManager(api_key="test-key")
    responses = []
    loading_states = []
    # 直接连接到 list.append，方便断言信号是否发出、发出了什么。
    manager.response_received.connect(responses.append)
    manager.loading_changed.connect(loading_states.append)

    manager.send_query("   ")

    assert responses == ["❌ 请输入有效的查询内容"]
    assert loading_states == []
    assert manager.thread is None


def test_ai_manager_ignores_stale_worker_result():
    """
    XMind 七、AI推荐对话：
    并发/连续请求时，只转发当前最新请求的返回结果。
    """

    manager = AIChatManager(api_key="test-key")
    responses = []
    loading_states = []
    manager.response_received.connect(responses.append)
    manager.loading_changed.connect(loading_states.append)
    manager._active_request_id = 2

    # request_id=1 是旧请求，应该被忽略。
    manager._on_result_ready(1, "旧结果")
    assert responses == []
    assert loading_states == []

    # request_id=2 是当前最新请求，才应该展示给用户。
    manager._on_result_ready(2, "最新结果")
    assert responses == ["最新结果"]
    assert loading_states == [False]


def test_ai_manager_default_products_and_customer_history_prompt(tmp_path):
    """
    XMind 七、AI推荐对话：
    无商品库时使用默认商品；识别用户后把最近历史画像写入系统提示词。
    """

    tx_dir = tmp_path / "Transaction"
    tx_dir.mkdir()
    buy_time = datetime(2026, 4, 12, 12, 0, 0)
    _write_tx(
        tx_dir / "u001.bin",
        buyer_id="u001",
        buy_time=buy_time,
        total_price=15.5,
        details=[{"product_name": "薯片", "product_category": "零食", "buy_quantity": 3}],
    )

    manager = AIChatManager(api_key="test-key")
    manager.transaction_dir = str(tx_dir)
    # 空商品列表会触发默认商品库，避免 prompt 里完全没有可推荐商品。
    manager.set_products([])
    # 设置当前用户后，会读取交易文件并生成历史画像。
    manager.set_customer_history("u001")

    assert "默认红烧牛肉面" in manager.system_prompt
    assert "客户ID：u001" in manager.system_prompt
    assert "薯片(3次)" in manager.system_prompt
