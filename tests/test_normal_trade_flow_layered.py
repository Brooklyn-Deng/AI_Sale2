"""
普通用户端购买交易链路测试。

这个文件主要对应 XMind 的：
1. 五、普通用户端
   - 商品购买数量增加/减少。
   - 购买数量不能小于 0。
   - 购买数量不能超过库存。
   - 成功生成 transaction 交易文件。
   - transaction_summary / transaction_details / buyer_info 字段完整。
   - 交易成功后库存同步扣减。
   - 空购物车不能提交交易。
2. 八、数据文件与持久化
   - 商品 bin 文件能被读取。
   - 交易 bin 文件能被写入并回溯到购买者和商品明细。

为什么这个文件叫 layered：
这里把真实 UI、YOLO、torch、AI 对话都替换成最小 fake 对象，
只保留普通用户购买流程需要的“表格层、数量层、交易文件层、库存层”。
这样测试稳定、速度快，也更适合面试时说明业务数据流。
"""

import importlib
import pickle
import sys
import types
from pathlib import Path


class _CapturedMessageBox:
    """统一收集 QMessageBox 调用，便于断言是否触发提示。"""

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


class _FakeSignal:
    """最小化 signal，满足 connect 调用。"""

    def connect(self, _fn):
        return None


class _FakeQt:
    """模拟 Qt 常量，业务代码只需要这些属性，不需要真实 Qt 环境。"""

    AlignCenter = 0
    KeepAspectRatio = 1
    SmoothTransformation = 2
    ItemIsEditable = 4


class _FakeItem:
    """模拟 QTableWidgetItem，只保留 text/setText 两个行为。"""

    def __init__(self, text):
        self._text = str(text)

    def text(self):
        return self._text

    def setText(self, text):
        self._text = str(text)


class _FakeLabel:
    """模拟 QLabel：支持数量文本与图片占位相关接口。"""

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
    """模拟一张已存在的识别结果图，让 _success_transaction 通过图片校验。"""

    def isNull(self):
        return False


class _FakeTextEdit:
    """模拟交易结果文本框，只记录 clear 是否被调用。"""

    def __init__(self):
        self.cleared = False

    def clear(self):
        self.cleared = True


class _FakeTable:
    """模拟表格数据存储：只实现本次测试真正需要的方法。"""

    def __init__(self, rows):
        self._rows = rows
        self._items = {}

    def rowCount(self):
        return self._rows

    def setItem(self, row, col, item):
        self._items[(row, col)] = item

    def item(self, row, col):
        return self._items[(row, col)]


def _install_sys_normal_import_stubs(monkeypatch):
    """
    为 sys_normal_logic 提供最小依赖桩。

    目标：只加载模块并测试纯业务方法，不触发真实 Qt / YOLO / torch 依赖。
    """

    # 1) PyQt5 相关桩
    pyqt5 = types.ModuleType("PyQt5")
    qtcore = types.ModuleType("PyQt5.QtCore")
    qtcore.pyqtSignal = lambda *_a, **_k: _FakeSignal()

    qtgui = types.ModuleType("PyQt5.QtGui")
    qtgui.QColor = object
    qtgui.QTextCursor = type("QTextCursor", (), {"End": 0})

    qtwidgets = types.ModuleType("PyQt5.QtWidgets")

    class _FakeQMainWindow:
        pass

    qtwidgets.QMainWindow = _FakeQMainWindow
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
    qt_mod.Qt = _FakeQt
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

    # 2) UI 桩
    ui_pkg = types.ModuleType("ui_py")
    ui_normal = types.ModuleType("ui_py.sys_normal")

    class _FakeUiMainWindowNormal:
        pass

    ui_normal.Ui_MainWindow_normal = _FakeUiMainWindowNormal
    monkeypatch.setitem(sys.modules, "ui_py", ui_pkg)
    monkeypatch.setitem(sys.modules, "ui_py.sys_normal", ui_normal)

    # 3) AI 管理器桩（避免真实线程和网络依赖）
    ai_mod = types.ModuleType("ai_chat_manager")

    class _FakeAIChatManager:
        def __init__(self, *args, **kwargs):
            return None

    ai_mod.AIChatManager = _FakeAIChatManager
    monkeypatch.setitem(sys.modules, "ai_chat_manager", ai_mod)

    # 4) YOLO / torch / cv2 桩
    ultra = types.ModuleType("ultralytics")

    class _FakeYOLO:
        def __init__(self, *_a, **_k):
            return None

        def __call__(self, *_a, **_k):
            return []

    ultra.YOLO = _FakeYOLO
    monkeypatch.setitem(sys.modules, "ultralytics", ultra)

    torch_mod = types.ModuleType("torch")
    torch_mod.Tensor = lambda *args, **kwargs: args
    monkeypatch.setitem(sys.modules, "torch", torch_mod)

    cv2_mod = types.ModuleType("cv2")
    monkeypatch.setitem(sys.modules, "cv2", cv2_mod)


def _import_sys_normal_logic(monkeypatch):
    """
    导入 sys_normal_logic 的统一入口。

    先安装 fake 依赖，再重新 import 模块，保证 sys_normal_logic 在导入阶段
    不会加载真实 PyQt/YOLO/torch。
    """

    _install_sys_normal_import_stubs(monkeypatch)
    if "sys_normal_logic" in sys.modules:
        del sys.modules["sys_normal_logic"]
    return importlib.import_module("sys_normal_logic")


def _build_fake_window_for_trade(tmp_path, buy_qty="1", stock="10", price="3.50"):
    """
    构建一个可调用 save_transaction/_success_transaction 的“最小窗口对象”。

    分层思路：
    - 表格层：库存、价格、路径等输入
    - 购买层：buy_qty_labels 提供购买数量
    - 输出层：label_rec/textEdit_2 接收业务结果
    """

    # 先造一个合法商品 bin，供 save_transaction 读取 image_data / create_time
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
    # 表格列含义来自 sys_normal_logic.save_transaction：
    # 0=类别，1=名称，2=价格，3=库存，6=商品 bin 路径。
    table.setItem(0, 0, _FakeItem("饮料"))
    table.setItem(0, 1, _FakeItem("可乐"))
    table.setItem(0, 2, _FakeItem(price))
    table.setItem(0, 3, _FakeItem(stock))
    table.setItem(0, 6, _FakeItem(str(product_bin)))

    # 动态创建一个最小对象，挂载 save_transaction 需要的属性
    fake_window = types.SimpleNamespace()
    fake_window.tableWidget_3 = table
    fake_window.buy_qty_labels = [_FakeLabel(buy_qty)]
    fake_window.user_dict = {"user_id": "U001", "name": "测试用户", "cls": "普通用户"}
    fake_window.transaction_dir = str(tmp_path / "Transaction")
    Path(fake_window.transaction_dir).mkdir(parents=True, exist_ok=True)
    fake_window.label_rec = _FakeLabel()
    fake_window.textEdit_2 = _FakeTextEdit()

    # 避免触发真实图片合成逻辑，直接返回占位对象
    fake_window._synthesize_product_images = lambda _details: object()
    return fake_window


def test_buy_plus_and_minus_boundary(monkeypatch):
    """
    用例层级：数量输入边界
    1) + 号不能超过库存
    2) - 号不能小于 0
    """

    mod = _import_sys_normal_logic(monkeypatch)
    _CapturedMessageBox.reset()

    fake_window = types.SimpleNamespace()
    fake_window.tableWidget_3 = _FakeTable(rows=1)
    # 库存只有 1，方便验证“不能超过库存”的边界。
    fake_window.tableWidget_3.setItem(0, 3, _FakeItem("1"))
    fake_window.buy_qty_labels = [_FakeLabel("0")]

    # 第一次 +1，合法，数量从 0 -> 1
    mod.NormalMainWindow.buy_plus(fake_window, 0)
    assert fake_window.buy_qty_labels[0].text() == "1"

    # 第二次 +1，超过库存，应拦截并触发 warning
    mod.NormalMainWindow.buy_plus(fake_window, 0)
    assert fake_window.buy_qty_labels[0].text() == "1"
    assert len(_CapturedMessageBox.warnings) >= 1

    # 连续 -1 到 0，再继续 -1，仍应保持 0
    mod.NormalMainWindow.buy_minus(fake_window, 0)
    mod.NormalMainWindow.buy_minus(fake_window, 0)
    assert fake_window.buy_qty_labels[0].text() == "0"


def test_save_transaction_success_writes_bin_with_schema(monkeypatch, tmp_path):
    """
    用例层级：交易主流程（成功路径）
    1) 准备一条合法购买记录
    2) 调用 save_transaction
    3) 断言生成 transaction 文件且字段完整
    """

    mod = _import_sys_normal_logic(monkeypatch)
    _CapturedMessageBox.reset()
    fake_window = _build_fake_window_for_trade(tmp_path, buy_qty="2", stock="10", price="3.50")

    # 执行下单：此方法会根据表格和购买数量生成 transaction bin。
    mod.NormalMainWindow.save_transaction(fake_window)

    # 交易文件应被创建
    tx_files = list(Path(fake_window.transaction_dir).glob("TR_*.bin"))
    assert len(tx_files) == 1

    # 核心 schema 断言
    data = pickle.loads(tx_files[0].read_bytes())
    assert set(data.keys()) == {"buyer_info", "transaction_summary", "transaction_details"}
    assert data["buyer_info"]["user_id"] == "U001"
    assert data["transaction_summary"]["total_products"] == 1
    assert data["transaction_summary"]["total_price"] == 7.0
    assert data["transaction_details"][0]["remaining_stock"] == 8


def test_save_transaction_all_zero_shows_info_and_does_not_create_file(monkeypatch, tmp_path):
    """
    用例层级：交易主流程（空购物车路径）
    1) 购买数量为 0
    2) 调用 save_transaction
    3) 断言：有提示、无交易文件
    """

    mod = _import_sys_normal_logic(monkeypatch)
    _CapturedMessageBox.reset()
    fake_window = _build_fake_window_for_trade(tmp_path, buy_qty="0", stock="10", price="3.50")

    # 购买数量为 0，相当于空购物车，应该提示而不是生成交易。
    mod.NormalMainWindow.save_transaction(fake_window)

    tx_files = list(Path(fake_window.transaction_dir).glob("TR_*.bin"))
    assert len(tx_files) == 0
    assert len(_CapturedMessageBox.infos) >= 1
    assert fake_window.label_rec.cleared is True


def test_success_transaction_updates_stock_and_resets_ui(monkeypatch, tmp_path):
    """
    用例层级：库存落盘（成功路径）
    1) 先手工构造 transaction_details（模拟已下单）
    2) 调用 _success_transaction
    3) 断言：商品库存写回 bin、界面数量清零
    """

    mod = _import_sys_normal_logic(monkeypatch)
    _CapturedMessageBox.reset()

    fake_window = _build_fake_window_for_trade(tmp_path, buy_qty="2", stock="10", price="3.50")

    # 让 _success_transaction 能通过“图片已存在”校验
    fake_window.label_rec.setPixmap(_FakePixmap())

    product_bin_path = fake_window.tableWidget_3.item(0, 6).text()
    # 模拟 save_transaction 已经算好的交易明细，重点测试确认交易后的库存落盘。
    fake_window.transaction_details = [
        {
            "original_bin_path": product_bin_path,
            "remaining_stock": 8,
            "product_name": "可乐",
        }
    ]

    mod.NormalMainWindow._success_transaction(fake_window)

    # 库存落盘验证
    with open(product_bin_path, "rb") as f:
        product_info = pickle.load(f)
    assert product_info["quantity"] == 8

    # UI 状态验证：库存列与购买数量标签同步更新
    assert fake_window.tableWidget_3.item(0, 3).text() == "8"
    assert fake_window.buy_qty_labels[0].text() == "0"
    assert fake_window.textEdit_2.cleared is True
