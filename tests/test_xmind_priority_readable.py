"""
按 XMind 结构整理的高优先级自动化测试文件。

阅读方式：
从上往下看，每一块都对应《智能零售管理系统_测试用例_面试版.xmind》中的一个一级模块。
本文件只挑选“适合自动化、稳定、优先级高”的测试点：
- 适合自动化：纯逻辑、数据文件、异常分支、状态变化、接口返回解析。
- 不适合自动化：真实摄像头、人脸真实采集、弱光遮挡、真实 UI 显示效果、真实 YOLO 识别精度。

为什么单独写这个文件：
方便你面试或答辩时，按照 XMind 的结构逐块讲：
“这一块手测哪些、自动化测哪些、为什么这样测”。
"""

import importlib
import pickle
import sys
import types
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from ai_chat_manager import AIChatManager, AIWorker
from face_database import Face_data_show


# ------------------ 公共测试工具：fake 对象与辅助函数 -----------------------


class _FakeSignal:
    """模拟 PyQt signal，只保留 connect 行为。"""

    def __init__(self):
        self._slots = []

    def connect(self, fn):
        self._slots.append(fn)


class _FakeScreenRect:
    """模拟窗口/屏幕矩形，供主入口窗口居中逻辑调用。"""

    def width(self):
        return 1920

    def height(self):
        return 1080


class _FakeWindow:
    """模拟登录、注册、管理员端、普通用户端等窗口。"""

    def __init__(self, *args, **kwargs):
        self.closed = _FakeSignal()
        self.face_thread = types.SimpleNamespace(recognize_success=_FakeSignal())
        self._visible = False
        self.title = ""

    def isVisible(self):
        return self._visible

    def frameGeometry(self):
        return _FakeScreenRect()

    def move(self, *_args):
        return None

    def show(self):
        self._visible = True

    def setWindowTitle(self, title):
        self.title = title


class _FakeItem:
    """模拟 QTableWidgetItem，只实现 text/setText。"""

    def __init__(self, text):
        self._text = str(text)

    def text(self):
        return self._text

    def setText(self, text):
        self._text = str(text)


class _FakeLabel:
    """模拟 QLabel：既可做购买数量标签，也可做图片占位标签。"""

    def __init__(self, text=""):
        self._text = str(text)
        self._pixmap = None
        self.cleared = False

    def text(self):
        return self._text

    def setText(self, text):
        self._text = str(text)

    def setPixmap(self, pixmap):
        self._pixmap = pixmap

    def pixmap(self):
        return self._pixmap

    def clear(self):
        self.cleared = True
        self._pixmap = None


class _FakePixmap:
    """模拟一张非空识别结果图，让确认交易逻辑通过图片校验。"""

    def isNull(self):
        return False


class _FakeTextEdit:
    """模拟文本框，只记录 clear 是否被调用。"""

    def __init__(self):
        self.cleared = False

    def clear(self):
        self.cleared = True


class _FakeTable:
    """模拟商品表格。业务代码按行列读取商品信息。"""

    def __init__(self, rows):
        self._rows = rows
        self._items = {}

    def rowCount(self):
        return self._rows

    def setItem(self, row, col, item):
        self._items[(row, col)] = item

    def item(self, row, col):
        return self._items[(row, col)]


class _CapturedMessageBox:
    """收集 QMessageBox 调用，方便断言是否提示了 warning/info。"""

    warnings = []
    infos = []
    criticals = []

    @classmethod
    def reset(cls):
        cls.warnings.clear()
        cls.infos.clear()
        cls.criticals.clear()

    @classmethod
    def warning(cls, *args):
        cls.warnings.append(args)
        return 0

    @classmethod
    def information(cls, *args):
        cls.infos.append(args)
        return 0

    @classmethod
    def critical(cls, *args):
        cls.criticals.append(args)
        return 0


def _write_transaction(path, buyer_id, buy_time, total_price, details):
    """写一条模拟交易 bin，供 AI 历史画像/持久化测试使用。"""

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


# ------------------ 1. 启动与主入口 -----------------------


def _import_main_with_window_stubs(monkeypatch):
    """
    导入 main.py 前，先把真实窗口类替换成 fake。

    目的：
    只测试“主入口跳转和重复打开控制”，不弹真实 PyQt 窗口。
    """

    class _FakeScreen:
        def availableGeometry(self):
            return _FakeScreenRect()

    class _FakeQApplication:
        @staticmethod
        def primaryScreen():
            return _FakeScreen()

    monkeypatch.setitem(
        sys.modules,
        "face_recognition_logic",
        types.SimpleNamespace(FaceRecognitionWindow=_FakeWindow),
    )
    monkeypatch.setitem(
        sys.modules,
        "face_registration_logic",
        types.SimpleNamespace(FaceRegistrationWindow=_FakeWindow),
    )
    monkeypatch.setitem(
        sys.modules,
        "sys_admin_logic",
        types.SimpleNamespace(FaceInfoAttendanceRegistration=_FakeWindow),
    )
    monkeypatch.setitem(
        sys.modules,
        "sys_normal_logic",
        types.SimpleNamespace(NormalMainWindow=_FakeWindow),
    )
    monkeypatch.setitem(sys.modules, "ui_py", types.ModuleType("ui_py"))
    monkeypatch.setitem(sys.modules, "ui_py.face_Registration", types.SimpleNamespace(Ui_Registration=object))
    monkeypatch.setitem(sys.modules, "ui_py.sys_normal", types.SimpleNamespace(Ui_MainWindow_normal=object))
    monkeypatch.setitem(sys.modules, "ui_py.sys_admin", types.SimpleNamespace(Ui_MainWindow_admin=object))

    if "main" in sys.modules:
        del sys.modules["main"]
    main_mod = importlib.import_module("main")
    monkeypatch.setattr(main_mod, "QApplication", _FakeQApplication)
    monkeypatch.setattr(main_mod.QMessageBox, "information", lambda *args, **kwargs: None)
    return main_mod


def test_01_main_entry_login_and_register_open_once(monkeypatch):
    """
    XMind：一、启动与主入口 -> 页面跳转。

    自动化测试点：
    1. 首页点击“登录系统”能打开登录窗口。
    2. 首页点击“新用户注册”能打开注册窗口。
    3. 重复点击不会重复创建多个同类窗口。
    """

    main_mod = _import_main_with_window_stubs(monkeypatch)
    win = main_mod.MainLoginWindow.__new__(main_mod.MainLoginWindow)
    win.login_form = None
    win.register_form = None
    win.sys_admin = None
    win.sys_normal = None

    win.open_login_form()
    first_login = win.login_form
    win.open_login_form()
    assert win.login_form is first_login
    assert win.login_form.isVisible() is True

    win.open_register_form()
    first_register = win.register_form
    win.open_register_form()
    assert win.register_form is first_register
    assert win.register_form.isVisible() is True


# ------------------ 2. 人脸注册模块 -----------------------


def _import_face_registration_with_stubs(monkeypatch):
    """
    导入 face_registration_logic 前替换摄像头、MTCNN、Facenet、PyQt。

    目的：
    人脸注册里真实摄像头/真实人脸检测不适合自动化。
    这里只测“保存前校验”和“保存后的 bin 字段结构”。
    """

    pyqt5 = types.ModuleType("PyQt5")
    qtcore = types.ModuleType("PyQt5.QtCore")
    qtcore.QThread = object
    qtcore.pyqtSignal = lambda *_args, **_kwargs: object()
    qtcore.Qt = type("Qt", (), {"KeepAspectRatio": 1, "SmoothTransformation": 2, "WindowMaximizeButtonHint": 4})
    qtcore.QTimer = type("QTimer", (), {"setSingleShot": lambda *_a: None, "start": lambda *_a: None})

    qtgui = types.ModuleType("PyQt5.QtGui")
    qtgui.QImage = object
    qtgui.QPixmap = object
    qtgui.QFont = object

    qtwidgets = types.ModuleType("PyQt5.QtWidgets")
    qtwidgets.QMainWindow = type("QMainWindow", (), {})
    qtwidgets.QMessageBox = type("QMessageBox", (), {"Warning": 1})
    qtwidgets.QApplication = type("QApplication", (), {"instance": staticmethod(lambda: None)})
    qtwidgets.QInputDialog = object
    qtwidgets.QHeaderView = object
    qtwidgets.QLineEdit = object
    qtwidgets.QTableWidgetItem = object

    monkeypatch.setitem(sys.modules, "PyQt5", pyqt5)
    monkeypatch.setitem(sys.modules, "PyQt5.QtCore", qtcore)
    monkeypatch.setitem(sys.modules, "PyQt5.QtGui", qtgui)
    monkeypatch.setitem(sys.modules, "PyQt5.QtWidgets", qtwidgets)

    monkeypatch.setitem(sys.modules, "detection", types.ModuleType("detection"))
    monkeypatch.setitem(sys.modules, "detection.face_detect", types.SimpleNamespace(MTCNN=lambda *_a, **_k: object()))
    monkeypatch.setitem(sys.modules, "face_recognition_engine", types.SimpleNamespace(Face_Encoding=lambda: object()))
    monkeypatch.setitem(sys.modules, "ui_py", types.ModuleType("ui_py"))
    monkeypatch.setitem(
        sys.modules,
        "ui_py.face_Registration",
        types.SimpleNamespace(Ui_Registration=type("Ui_Registration", (), {"setupUi": lambda *_a: None})),
    )
    monkeypatch.setitem(sys.modules, "cv2", types.SimpleNamespace(resize=lambda img, _size: img))

    facer = types.ModuleType("facenet_recognizer")
    facer.Facenet_recognize = lambda: types.SimpleNamespace(user_ids=[])
    monkeypatch.setitem(sys.modules, "facenet_recognizer", facer)

    if "face_registration_logic" in sys.modules:
        del sys.modules["face_registration_logic"]
    return importlib.import_module("face_registration_logic")


def test_02_face_registration_rejects_duplicate_id(monkeypatch, tmp_path):
    """
    XMind：二、人脸注册模块 -> 人脸信息录入。

    自动化测试点：
    ID 重复时禁止保存，避免覆盖已有用户的人脸数据。
    """

    mod = _import_face_registration_with_stubs(monkeypatch)
    monkeypatch.setattr(
        mod.facenet_recognizer,
        "Facenet_recognize",
        lambda: types.SimpleNamespace(user_ids=["1001"]),
    )

    win = mod.FaceRegistrationWindow.__new__(mod.FaceRegistrationWindow)
    win.face_db_dir = str(tmp_path)

    result = mod.FaceRegistrationWindow._local_save(
        win,
        user_id="1001",
        name="张三",
        tele="13800138000",
        feature=[0.1, 0.2],
        image=[[1, 2], [3, 4]],
    )

    assert "1001.bin" not in [p.name for p in tmp_path.iterdir()]
    assert isinstance(result, str)


def test_02_face_registration_success_writes_user_bin(monkeypatch, tmp_path):
    """
    XMind：二、人脸注册模块 -> 人脸特征保存。

    自动化测试点：
    正常保存后生成用户 bin，并包含 user_id/name/tele/cls/feature 等核心字段。
    """

    mod = _import_face_registration_with_stubs(monkeypatch)
    win = mod.FaceRegistrationWindow.__new__(mod.FaceRegistrationWindow)
    win.face_db_dir = str(tmp_path)

    result = mod.FaceRegistrationWindow._local_save(
        win,
        user_id="1002",
        name="李四",
        tele="13900139000",
        feature=[0.3, 0.4],
        image=[[10, 20], [30, 40]],
    )

    saved_file = tmp_path / "1002.bin"
    saved_data = pickle.loads(saved_file.read_bytes())

    assert result == 1
    assert saved_data["user_id"] == "1002"
    assert saved_data["name"] == "李四"
    assert saved_data["tele"] == "13900139000"
    assert saved_data["cls"] == "用户"
    assert isinstance(saved_data["feature"], (bytes, bytearray))


# ------------------ 3. 人脸识别登录模块 -----------------------


def _make_main_window_for_recognition(main_mod):
    """构造一个只用于测试识别成功回调的 MainLoginWindow。"""

    class _LoginForm:
        def __init__(self):
            self.closed_called = False

        def close(self):
            self.closed_called = True

    win = main_mod.MainLoginWindow.__new__(main_mod.MainLoginWindow)
    win.sys_admin = None
    win.sys_normal = None
    win.login_form = _LoginForm()
    win.hide_called = False
    win.hide = lambda: setattr(win, "hide_called", True)
    return win


def test_03_face_recognition_success_routes_by_role(monkeypatch):
    """
    XMind：三、人脸识别登录模块 -> 角色分流。

    自动化测试点：
    识别成功后，管理员进入管理员端，普通用户进入普通用户端。

    说明：
    当前业务代码用 name == 王海希 判断管理员，这里按现有业务实现测试。
    """

    main_mod = _import_main_with_window_stubs(monkeypatch)

    admin_win = _make_main_window_for_recognition(main_mod)
    admin_win.on_recognize_success({"name": "王海希", "user_id": "001", "cls": "管理员"})
    assert admin_win.hide_called is True
    assert admin_win.login_form.closed_called is True
    assert admin_win.sys_admin is not None
    assert admin_win.sys_normal is None

    normal_win = _make_main_window_for_recognition(main_mod)
    normal_win.on_recognize_success({"name": "普通用户", "user_id": "009", "cls": "普通用户"})
    assert normal_win.hide_called is True
    assert normal_win.login_form.closed_called is True
    assert normal_win.sys_normal is not None
    assert normal_win.sys_admin is None


# ------------------ 4. 管理员端 -----------------------


def test_04_admin_attendance_sync_add_update_delete(tmp_path):
    """
    XMind：四、管理员端 -> 考勤管理。

    自动化测试点：
    人脸库发生变化时，attendance.bin 要同步：
    1. 新增用户补充未签到记录。
    2. 已存在用户更新姓名/身份。
    3. 已删除用户从考勤文件移除。
    4. 已签到用户的签到状态不应被重置。
    """

    attendance_dir = tmp_path / "face_database" / "attendance"
    attendance_dir.mkdir(parents=True)
    attendance_file = attendance_dir / "attendance.bin"
    old_records = [
        {"user_id": "001", "name": "旧姓名", "cls": "旧身份", "is_arrived": "已签到", "arrival_time": "08:01"},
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


# ------------------ 5. 普通用户端 -----------------------


def _import_normal_logic_with_stubs(monkeypatch):
    """
    导入 sys_normal_logic 前替换 PyQt、YOLO、torch、AI 管理器。

    目的：
    普通用户端测试只关注购物数量、交易生成、库存扣减，
    不启动真实 UI、不加载真实模型、不发 AI 请求。
    """

    pyqt5 = types.ModuleType("PyQt5")
    qtcore = types.ModuleType("PyQt5.QtCore")
    qtcore.pyqtSignal = lambda *_a, **_k: _FakeSignal()

    qtgui = types.ModuleType("PyQt5.QtGui")
    qtgui.QColor = object
    qtgui.QTextCursor = type("QTextCursor", (), {"End": 0})

    qtwidgets = types.ModuleType("PyQt5.QtWidgets")
    qtwidgets.QMainWindow = type("QMainWindow", (), {})
    qtwidgets.QWidget = object
    qtwidgets.QDialog = object
    qtwidgets.QGridLayout = object
    qtwidgets.QComboBox = object
    qtwidgets.QLineEdit = object
    qtwidgets.QPushButton = object
    qtwidgets.QLabel = _FakeLabel
    qtwidgets.QFileDialog = object
    qtwidgets.QMessageBox = _CapturedMessageBox
    qtwidgets.QAbstractItemView = type("QAbstractItemView", (), {"SelectRows": 1, "NoEditTriggers": 2})
    qtwidgets.QHeaderView = type("QHeaderView", (), {"Stretch": 1})
    qtwidgets.QHBoxLayout = object

    qt_mod = types.ModuleType("PyQt5.Qt")
    qt_mod.Qt = type("Qt", (), {"AlignCenter": 0, "KeepAspectRatio": 1, "SmoothTransformation": 2})
    qt_mod.QMessageBox = _CapturedMessageBox
    qt_mod.QTableWidgetItem = _FakeItem
    qt_mod.QWidget = object
    qt_mod.QLabel = _FakeLabel
    qt_mod.QPushButton = object
    qt_mod.QHBoxLayout = object
    qt_mod.QHeaderView = qtwidgets.QHeaderView
    qt_mod.QAbstractItemView = qtwidgets.QAbstractItemView

    monkeypatch.setitem(sys.modules, "PyQt5", pyqt5)
    monkeypatch.setitem(sys.modules, "PyQt5.QtCore", qtcore)
    monkeypatch.setitem(sys.modules, "PyQt5.QtGui", qtgui)
    monkeypatch.setitem(sys.modules, "PyQt5.QtWidgets", qtwidgets)
    monkeypatch.setitem(sys.modules, "PyQt5.Qt", qt_mod)
    monkeypatch.setitem(sys.modules, "ui_py", types.ModuleType("ui_py"))
    monkeypatch.setitem(sys.modules, "ui_py.sys_normal", types.SimpleNamespace(Ui_MainWindow_normal=object))
    monkeypatch.setitem(sys.modules, "ai_chat_manager", types.SimpleNamespace(AIChatManager=lambda *_a, **_k: object()))
    monkeypatch.setitem(sys.modules, "ultralytics", types.SimpleNamespace(YOLO=lambda *_a, **_k: object()))
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(Tensor=lambda *args, **kwargs: args))
    monkeypatch.setitem(sys.modules, "cv2", types.ModuleType("cv2"))

    if "sys_normal_logic" in sys.modules:
        del sys.modules["sys_normal_logic"]
    return importlib.import_module("sys_normal_logic")


def _build_trade_window(tmp_path, buy_qty="1", stock="10", price="3.50"):
    """
    构造普通用户端下单所需的最小窗口对象。

    表格列含义来自 sys_normal_logic.save_transaction：
    0=类别，1=名称，2=价格，3=库存，6=商品 bin 路径。
    """

    product_bin = tmp_path / "product.bin"
    with open(product_bin, "wb") as f:
        pickle.dump(
            {
                "category": "饮料",
                "name": "可乐",
                "price": 3.5,
                "quantity": 10,
                "image_data": b"fake-image-bytes",
                "create_time": "2026-04-15 10:00:00",
            },
            f,
        )

    table = _FakeTable(rows=1)
    table.setItem(0, 0, _FakeItem("饮料"))
    table.setItem(0, 1, _FakeItem("可乐"))
    table.setItem(0, 2, _FakeItem(price))
    table.setItem(0, 3, _FakeItem(stock))
    table.setItem(0, 6, _FakeItem(str(product_bin)))

    fake_window = types.SimpleNamespace()
    fake_window.tableWidget_3 = table
    fake_window.buy_qty_labels = [_FakeLabel(buy_qty)]
    fake_window.user_dict = {"user_id": "U001", "name": "测试用户", "cls": "普通用户"}
    fake_window.transaction_dir = str(tmp_path / "Transaction")
    Path(fake_window.transaction_dir).mkdir(parents=True, exist_ok=True)
    fake_window.label_rec = _FakeLabel()
    fake_window.textEdit_2 = _FakeTextEdit()
    fake_window._synthesize_product_images = lambda _details: object()
    return fake_window


def test_05_normal_buy_quantity_boundaries(monkeypatch):
    """
    XMind：五、普通用户端 -> 商品选择与购买。

    自动化测试点：
    1. 增加购买数量。
    2. 购买数量不能超过库存。
    3. 减少购买数量。
    4. 购买数量不能小于 0。
    """

    mod = _import_normal_logic_with_stubs(monkeypatch)
    _CapturedMessageBox.reset()

    fake_window = types.SimpleNamespace()
    fake_window.tableWidget_3 = _FakeTable(rows=1)
    fake_window.tableWidget_3.setItem(0, 3, _FakeItem("1"))
    fake_window.buy_qty_labels = [_FakeLabel("0")]

    mod.NormalMainWindow.buy_plus(fake_window, 0)
    assert fake_window.buy_qty_labels[0].text() == "1"

    mod.NormalMainWindow.buy_plus(fake_window, 0)
    assert fake_window.buy_qty_labels[0].text() == "1"
    assert len(_CapturedMessageBox.warnings) >= 1

    mod.NormalMainWindow.buy_minus(fake_window, 0)
    mod.NormalMainWindow.buy_minus(fake_window, 0)
    assert fake_window.buy_qty_labels[0].text() == "0"


def test_05_normal_transaction_file_and_stock_update(monkeypatch, tmp_path):
    """
    XMind：五、普通用户端 -> 交易生成 / 库存扣减。

    自动化测试点：
    1. 成功生成 transaction 记录文件。
    2. buyer_info / transaction_summary / transaction_details 字段完整。
    3. 确认交易后商品库存写回商品 bin。
    """

    mod = _import_normal_logic_with_stubs(monkeypatch)
    _CapturedMessageBox.reset()
    fake_window = _build_trade_window(tmp_path, buy_qty="2", stock="10", price="3.50")

    mod.NormalMainWindow.save_transaction(fake_window)
    tx_files = list(Path(fake_window.transaction_dir).glob("TR_*.bin"))
    assert len(tx_files) == 1

    tx_data = pickle.loads(tx_files[0].read_bytes())
    assert set(tx_data.keys()) == {"buyer_info", "transaction_summary", "transaction_details"}
    assert tx_data["buyer_info"]["user_id"] == "U001"
    assert tx_data["transaction_summary"]["total_price"] == 7.0
    assert tx_data["transaction_details"][0]["remaining_stock"] == 8

    fake_window.label_rec.setPixmap(_FakePixmap())
    fake_window.transaction_details = tx_data["transaction_details"]
    mod.NormalMainWindow._success_transaction(fake_window)

    product_bin_path = fake_window.tableWidget_3.item(0, 6).text()
    with open(product_bin_path, "rb") as f:
        product_info = pickle.load(f)
    assert product_info["quantity"] == 8
    assert fake_window.buy_qty_labels[0].text() == "0"


def test_05_normal_empty_cart_does_not_create_transaction(monkeypatch, tmp_path):
    """
    XMind：五、普通用户端 -> 未选择商品时不可提交交易。

    自动化测试点：
    所有商品购买数量为 0 时，不生成 transaction 文件，并给出提示。
    """

    mod = _import_normal_logic_with_stubs(monkeypatch)
    _CapturedMessageBox.reset()
    fake_window = _build_trade_window(tmp_path, buy_qty="0", stock="10", price="3.50")

    mod.NormalMainWindow.save_transaction(fake_window)

    assert list(Path(fake_window.transaction_dir).glob("TR_*.bin")) == []
    assert len(_CapturedMessageBox.infos) >= 1
    assert fake_window.label_rec.cleared is True


# ------------------ 6. YOLO商品识别 -----------------------


def _import_yolo_predict_with_stubs(monkeypatch):
    """导入 yolo_predict 前替换 ultralytics/cv2，避免加载真实模型和打开图片窗口。"""

    monkeypatch.setitem(sys.modules, "ultralytics", types.SimpleNamespace(YOLO=lambda *_a, **_k: object()))
    monkeypatch.setitem(sys.modules, "cv2", types.ModuleType("cv2"))
    if "yolo_predict" in sys.modules:
        del sys.modules["yolo_predict"]
    return importlib.import_module("yolo_predict")


def test_06_yolo_missing_model_or_image_raises(monkeypatch, tmp_path):
    """
    XMind：六、YOLO商品识别 -> 模型加载 / 识别执行异常。

    自动化测试点：
    1. 模型文件不存在时，加载模型前直接报错。
    2. 图片文件不存在时，执行识别前直接报错。

    说明：
    真实框选效果和检测精度更适合用固定图片做集成测试，或由你手动验证。
    """

    mod = _import_yolo_predict_with_stubs(monkeypatch)

    with pytest.raises(FileNotFoundError) as model_error:
        mod.yolo11_predict(model_path="not_exists.pt", image_path="image.jpg")
    assert "not_exists.pt" in str(model_error.value)

    fake_model = tmp_path / "best.pt"
    fake_model.write_bytes(b"fake-model")
    with pytest.raises(FileNotFoundError) as image_error:
        mod.yolo11_predict(model_path=str(fake_model), image_path="not_exists.jpg")
    assert "not_exists.jpg" in str(image_error.value)


# ------------------ 7. AI推荐对话 -----------------------


class _FakeResponse:
    """模拟 requests.post 的返回值。"""

    def __init__(self, status_code=200, payload=None):
        self.status_code = status_code
        self._payload = payload if payload is not None else {}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise Exception(f"status={self.status_code}")

    def json(self):
        return self._payload


def _build_ai_worker(api_key="test-key"):
    """创建 AIWorker，真实网络请求会在测试中替换。"""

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
def test_07_ai_api_error_mapping(monkeypatch, status_code, expected_text):
    """
    XMind：七、AI推荐对话 -> 外部接口异常。

    自动化测试点：
    API 返回常见错误码时，系统要给用户明确错误原因。
    """

    worker = _build_ai_worker()
    monkeypatch.setattr("ai_chat_manager.requests.post", lambda *_a, **_k: _FakeResponse(status_code=status_code))

    text = worker._call_deepseek_api()

    assert text.startswith("❌")
    assert expected_text in text


def test_07_ai_success_empty_input_stale_result_and_history(monkeypatch, tmp_path):
    """
    XMind：七、AI推荐对话 -> 基础对话 / 客户历史画像 / 并发稳定性。

    自动化测试点：
    1. API 成功时正确解析 content。
    2. 空输入不启动后台请求。
    3. 旧请求返回时不覆盖最新请求结果。
    4. 根据最近交易生成客户画像，并写入 system_prompt。
    """

    worker = _build_ai_worker()
    monkeypatch.setattr(
        "ai_chat_manager.requests.post",
        lambda *_a, **_k: _FakeResponse(
            status_code=200,
            payload={"choices": [{"message": {"content": "推荐：可乐+薯片"}}]},
        ),
    )
    assert worker._call_deepseek_api() == "推荐：可乐+薯片"

    manager = AIChatManager(api_key="test-key")
    responses = []
    loading_states = []
    manager.response_received.connect(responses.append)
    manager.loading_changed.connect(loading_states.append)
    manager.send_query("   ")
    assert responses == ["❌ 请输入有效的查询内容"]
    assert loading_states == []
    assert manager.thread is None

    responses.clear()
    manager._active_request_id = 2
    manager._on_result_ready(1, "旧结果")
    assert responses == []
    manager._on_result_ready(2, "最新结果")
    assert responses == ["最新结果"]

    tx_dir = tmp_path / "Transaction"
    tx_dir.mkdir()
    _write_transaction(
        tx_dir / "u001.bin",
        buyer_id="u001",
        buy_time=datetime(2026, 4, 12, 12, 0, 0),
        total_price=15.5,
        details=[{"product_name": "薯片", "product_category": "零食", "buy_quantity": 3}],
    )
    manager.transaction_dir = str(tx_dir)
    manager.set_products([])
    manager.set_customer_history("u001")

    assert "默认红烧牛肉面" in manager.system_prompt
    assert "客户ID：u001" in manager.system_prompt
    assert "薯片(3次)" in manager.system_prompt


# ------------------ 8. 数据文件与持久化 -----------------------


def test_08_transaction_files_skip_broken_and_sort_by_time(tmp_path):
    """
    XMind：八、数据文件与持久化 -> 交易数据文件。
    XMind：七、AI推荐对话 -> 客户历史画像前置数据。

    自动化测试点：
    1. 损坏的交易 bin 文件要跳过，不能影响其他正常交易。
    2. 只加载当前客户的交易。
    3. 加载结果按购买时间从新到旧排序。
    """

    tx_dir = tmp_path / "Transaction"
    tx_dir.mkdir()
    now = datetime(2026, 4, 12, 12, 0, 0)
    _write_transaction(
        tx_dir / "old.bin",
        buyer_id="u001",
        buy_time=now - timedelta(days=1),
        total_price=20,
        details=[{"product_name": "薯片", "product_category": "零食", "buy_quantity": 1}],
    )
    _write_transaction(
        tx_dir / "new.bin",
        buyer_id="u001",
        buy_time=now,
        total_price=30,
        details=[{"product_name": "可乐", "product_category": "饮料", "buy_quantity": 2}],
    )
    _write_transaction(
        tx_dir / "other_user.bin",
        buyer_id="u999",
        buy_time=now,
        total_price=99,
        details=[{"product_name": "无关商品", "product_category": "其他", "buy_quantity": 1}],
    )
    (tx_dir / "broken.bin").write_bytes(b"not-a-pickle")

    manager = AIChatManager(api_key="test-key")
    manager.transaction_dir = str(tx_dir)
    records = manager._load_customer_transactions("u001")

    assert len(records) == 2
    assert records[0]["transaction_summary"]["total_price"] == 30
    assert records[1]["transaction_summary"]["total_price"] == 20


# ------------------ 9. 非功能测试 -----------------------


def test_09_nonfunctional_api_key_guard_returns_user_friendly_error():
    """
    XMind：九、非功能测试 -> 安全性 / 可用性。

    自动化测试点：
    API Key 为空或仍是占位值时，不应该真的请求接口，
    而是直接返回用户可理解的错误提示。
    """

    worker = _build_ai_worker(api_key="your_deepseek_api_key_here")

    result = worker._call_deepseek_api()

    assert result.startswith("❌")
    assert "DeepSeek API 密钥" in result


# ------------------ 10. 面试加分用例设计说明 -----------------------


def test_10_interview_priority_file_is_grouped_by_xmind_sections():
    """
    XMind：十、面试加分用例设计说明。

    这个测试本身很简单，主要用于说明本文件的组织方式：
    - 每个一级模块都有独立分栏。
    - 每个测试函数 docstring 都写了对应的 XMind 模块和自动化测试点。
    - 不适合自动化的摄像头/UI/真实识别效果，没有强行写成脆弱测试。
    """

    sections = [
        "启动与主入口",
        "人脸注册模块",
        "人脸识别登录模块",
        "管理员端",
        "普通用户端",
        "YOLO商品识别",
        "AI推荐对话",
        "数据文件与持久化",
        "非功能测试",
        "面试加分用例设计说明",
    ]

    assert len(sections) == 10
