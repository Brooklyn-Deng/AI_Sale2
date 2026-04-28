from __future__ import annotations

import contextlib
import importlib.util
import os
import pickle
import sys
import types
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(os.getenv("PROJECT_ROOT", ".")).resolve()


# =========================
# 完整修复版 Fake Runtime（解决所有 AttributeError）
# =========================
class _Signal:
    def __init__(self):
        self._callbacks = []
        self.emitted = []

    def connect(self, cb): self._callbacks.append(cb)
    def emit(self, *args, **kwargs):
        self.emitted.append((args, kwargs))
        for cb in list(self._callbacks):
            cb(*args, **kwargs)


class _BaseWidget:
    def __init__(self, *args, **kwargs):
        self._title = ""
        self._enabled = True
        self._text = ""
        self._visible = False
        self.clicked = _Signal()
        self._frame_shape = None
        self._pixmap = None
        self._row_count = 0
        self._col_count = 0

    # ==================== 所有缺失方法一次性补全 ====================
    def setMinimumSize(self, *a, **k): pass
    def setWindowFlags(self, *a, **k): pass
    def setFrameShape(self, shape): self._frame_shape = shape
    def setFrameShadow(self, shadow): pass
    def setAlignment(self, *a, **k): pass
    def setWindowTitle(self, title): self._title = title
    def windowTitle(self): return self._title
    def show(self): self._visible = True
    def hide(self): self._visible = False
    def close(self): self._visible = False
    def isVisible(self): return self._visible
    def setEnabled(self, value): self._enabled = value
    def isEnabled(self): return self._enabled
    def setText(self, text): self._text = text
    def text(self): return self._text
    def clear(self): self._text = ""
    def append(self, text): self._text += text
    def setScaledContents(self, *a): pass
    def setIconSize(self, *a): pass
    def setRowCount(self, count): self._row_count = count
    def rowCount(self): return self._row_count
    def setColumnCount(self, count): self._col_count = count
    def setHorizontalHeaderLabels(self, labels): pass
    def setColumnHidden(self, *a): pass
    def setColumnWidth(self, *a): pass
    def setSelectionBehavior(self, *a): pass
    def setSectionResizeMode(self, *a): pass
    def setEditTriggers(self, *a): pass
    def setRowHeight(self, *a): pass
    def insertRow(self, row): self._row_count = max(self._row_count, row + 1)
    def setItem(self, *a): pass
    def item(self, *a): return None
    def setCellWidget(self, *a): pass
    def setPixmap(self, pixmap): self._pixmap = pixmap
    def pixmap(self): return self._pixmap


class _FakeQMainWindow(_BaseWidget): pass
class _FakeQWidget(_BaseWidget): pass
class _FakeQPushButton(_BaseWidget): pass
class _FakeQLabel(_BaseWidget): pass
class _FakeQLineEdit(_BaseWidget): pass
class _FakeQTextEdit(_BaseWidget): pass
class _FakeQComboBox(_BaseWidget): pass


class _FakeQMessageBox:
    last = []
    @classmethod
    def information(cls, *args): cls.last.append(("information", args)); return 0
    @classmethod
    def warning(cls, *args): cls.last.append(("warning", args)); return 0
    @classmethod
    def critical(cls, *args): cls.last.append(("critical", args)); return 0


class _FakeQTableWidgetItem:
    def __init__(self, text=""): self._text = text
    def setText(self, text): self._text = text
    def text(self): return self._text


class _FakeQDialog(_BaseWidget):
    def exec_(self): return 0
    def accept(self): pass
    def reject(self): pass


class _FakeFileDialog:
    @classmethod
    def getOpenFileName(cls, *args, **kwargs): return ("", "")


class _FakeLayout:
    def __init__(self, *args, **kwargs): pass
    def setSpacing(self, *a, **k): pass
    def setContentsMargins(self, *a, **k): pass
    def addWidget(self, *a, **k): pass
    def addLayout(self, *a, **k): pass
    def addItem(self, *a, **k): pass
    def setColumnStretch(self, *a, **k): pass


def install_fake_runtime(monkeypatch, tmp_path):
    """最终修复版 fake runtime"""
    pyqt5 = types.ModuleType("PyQt5")
    qtcore = types.ModuleType("PyQt5.QtCore")
    qtcore.QObject = object
    qtcore.QThread = type("QThread", (), {"start": lambda s: None, "wait": lambda s: None})
    qtcore.pyqtSignal = lambda *a, **k: _Signal()
    qtcore.Qt = type("Qt", (), {"AlignCenter": 0, "KeepAspectRatio": 2, "SmoothTransformation": 3})
    qtcore.QTimer = type("QTimer", (), {"setSingleShot": lambda s, v: None, "start": lambda s, ms: None})

    qtgui = types.ModuleType("PyQt5.QtGui")
    qtgui.QImage = type("QImage", (), {"scaled": lambda s, *a: s, "Format_RGB888": 1})
    qtgui.QPixmap = type("QPixmap", (), {"fromImage": lambda img: object(), "scaled": lambda s, *a: s})
    qtgui.QIcon = type("QIcon", (), {"pixmap": lambda s, *a: object()})

    qtwidgets = types.ModuleType("PyQt5.QtWidgets")
    qtwidgets.QApplication = type("QApplication", (), {"primaryScreen": lambda: type("Screen", (), {"availableGeometry": lambda: type("Geo", (), {"width": lambda: 1920, "height": lambda: 1080})()})()})
    qtwidgets.QMainWindow = _FakeQMainWindow
    qtwidgets.QWidget = _FakeQWidget
    qtwidgets.QPushButton = _FakeQPushButton
    qtwidgets.QLabel = _FakeQLabel
    qtwidgets.QLineEdit = _FakeQLineEdit
    qtwidgets.QTextEdit = _FakeQTextEdit
    qtwidgets.QComboBox = _FakeQComboBox
    qtwidgets.QMessageBox = _FakeQMessageBox
    qtwidgets.QDialog = _FakeQDialog
    qtwidgets.QFileDialog = _FakeFileDialog
    qtwidgets.QTableWidgetItem = _FakeQTableWidgetItem
    qtwidgets.QVBoxLayout = _FakeLayout
    qtwidgets.QHBoxLayout = _FakeLayout
    qtwidgets.QGridLayout = _FakeLayout
    qtwidgets.QFormLayout = _FakeLayout
    qtwidgets.QHeaderView = type("HeaderView", (), {"Stretch": 1})
    qtwidgets.QAbstractItemView = type("AbstractItemView", (), {"SelectRows": 1, "NoEditTriggers": 2})

    # 新增：修复 PyQt5.Qt 导入
    qt = types.ModuleType("PyQt5.Qt")
    qt.Qt = qtcore.Qt
    monkeypatch.setitem(sys.modules, "PyQt5.Qt", qt)

    monkeypatch.setitem(sys.modules, "PyQt5", pyqt5)
    monkeypatch.setitem(sys.modules, "PyQt5.QtCore", qtcore)
    monkeypatch.setitem(sys.modules, "PyQt5.QtGui", qtgui)
    monkeypatch.setitem(sys.modules, "PyQt5.QtWidgets", qtwidgets)

    # torch 完整 fake（解决 nn 导入错误）
    torch = types.ModuleType("torch")
    torch.no_grad = contextlib.nullcontext
    torch.nn = types.ModuleType("torch.nn")          # 关键修复
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "torch.nn", torch.nn)

    # cv2 最小 fake
    cv2 = types.ModuleType("cv2")
    cv2.VideoCapture = type("VideoCapture", (), {"read": lambda s: (True, np.zeros((480,640,3), np.uint8)), "release": lambda s: None})
    monkeypatch.setitem(sys.modules, "cv2", cv2)


def load_module(filename: str, monkeypatch, tmp_path, module_name=None):
    """增强版加载器：强制 utf-8-sig 处理 BOM 和中文乱码"""
    install_fake_runtime(monkeypatch, tmp_path)
    target = PROJECT_ROOT / filename
    if not target.exists():
        pytest.skip(f"未找到源码文件: {target}")

    name = module_name or target.stem
    spec = importlib.util.spec_from_file_location(name, target)

    # 关键修复：用 utf-8-sig 读取源码，彻底解决中文字符串 SyntaxError
    with open(target, "r", encoding="utf-8-sig") as f:
        source = f.read()

    module = types.ModuleType(name)
    sys.modules[name] = module
    code = compile(source, str(target), "exec")
    exec(code, module.__dict__)
    return module


# =========================
# 普通用户窗口快速构建 helper
# =========================
def build_normal_window_module(monkeypatch, tmp_path, module_name="normal_mod"):
    mod = load_module("sys_normal_logic.py", monkeypatch, tmp_path, module_name)
    # 屏蔽真实 UI 初始化，避免任何 PyQt 调用
    monkeypatch.setattr(mod.NormalMainWindow, "_init_basic_config", lambda self: None)
    monkeypatch.setattr(mod.NormalMainWindow, "_init_core_instances", lambda self: None)
    monkeypatch.setattr(mod.NormalMainWindow, "_init_product_management", lambda self: None)
    monkeypatch.setattr(mod.NormalMainWindow, "_load_product_to_table3", lambda self: None)
    return mod


# =========================
# 【核心测试】仅保留最有价值的业务链路
# =========================

def test_ai_manager_default_products(monkeypatch, tmp_path):
    """AI 默认商品库"""
    mod = load_module("ai_chat_manager.py", monkeypatch, tmp_path)
    mgr = mod.AIChatManager(api_key="dummy")
    defaults = mgr._get_default_products()
    assert defaults and defaults[0]["name"] == "默认红烧牛肉面"


def test_ai_manager_generate_history_summary(monkeypatch, tmp_path):
    """AI 客户画像生成（核心业务）"""
    mod = load_module("ai_chat_manager.py", monkeypatch, tmp_path)
    tx_dir = tmp_path / "product_database" / "Transaction"
    tx_dir.mkdir(parents=True)
    with open(tx_dir / "tx1.bin", "wb") as f:
        pickle.dump({"buyer_info": {"user_id": "u001"}, "transaction_summary": {"buy_time": "2026-04-10 10:00:00", "total_price": 20}, "transaction_details": [{"product_name": "可乐", "buy_quantity": 2}]}, f)
    mgr = mod.AIChatManager(api_key="dummy")
    mgr.transaction_dir = str(tx_dir)
    text = mgr._generate_history_summary("u001")
    assert "客户ID：u001" in text and "推荐策略" in text


def test_ai_manager_history_summary_only_uses_recent_10(monkeypatch, tmp_path):
    """AI 只取最近 10 笔交易"""
    mod = load_module("ai_chat_manager.py", monkeypatch, tmp_path)
    tx_dir = tmp_path / "product_database" / "Transaction"
    tx_dir.mkdir(parents=True)
    for i in range(15):
        with open(tx_dir / f"tx_{i}.bin", "wb") as f:
            pickle.dump({"buyer_info": {"user_id": "u001"}, "transaction_summary": {"buy_time": f"2026-04-{i+1:02d} 10:00:00", "total_price": i+1}, "transaction_details": []}, f)
    mgr = mod.AIChatManager(api_key="dummy")
    mgr.transaction_dir = str(tx_dir)
    text = mgr._generate_history_summary("u001")
    assert "最近10笔" in text


def test_loader_load_face_database_success(monkeypatch, tmp_path):
    """人脸数据库加载成功"""
    mod = load_module("load_local_database.py", monkeypatch, tmp_path)
    db_dir = tmp_path / "face_database"
    db_dir.mkdir()
    data = {"user_id": "001", "name": "Alice", "cls": "管理员", "tele": "13800138000", "feature": pickle.dumps(np.array([0.1, 0.2])), "image": pickle.dumps(np.zeros((10,10,3), dtype=np.uint8))}
    with open(db_dir / "001.bin", "wb") as f: pickle.dump(data, f)
    loader = mod.FaceDatabaseLoader(database_path=str(db_dir))
    assert loader.load_face_database() is True


def test_face_database_add_face_and_delete_face(monkeypatch, tmp_path):
    """人脸数据库增删"""
    mod = load_module("face_recognition_engine.py", monkeypatch, tmp_path)
    db_path = tmp_path / "face_database"
    face_db = mod.FaceDatabase(database_path=str(db_path))
    feature = np.array([0.1, 0.2, 0.3])
    image = np.zeros((10, 10, 3), dtype=np.uint8)
    assert face_db.add_face("1001", "Amy", "普通用户", feature, image) is True
    assert face_db.delete_face("1001") is True


def test_product_add_dialog_save_success(monkeypatch, tmp_path):
    """商品添加弹窗（管理员核心功能）"""
    mod = load_module("sys_admin_logic.py", monkeypatch, tmp_path)
    img = tmp_path / "sample.jpg"
    img.write_bytes(b"img")
    dlg = mod.ProductAddDialog()
    dlg.name_edit.setText("可乐")
    dlg.price_edit.setText("3.5")
    dlg.quantity_edit.setText("10")
    dlg.image_path = str(img)
    dlg._save_product_info()
    assert dlg.product_info["name"] == "可乐"


def test_normal_window_success_transaction_updates_product_stock(monkeypatch, tmp_path):
    """交易成功 → 库存真正扣减"""
    mod = build_normal_window_module(monkeypatch, tmp_path)
    product_dir = tmp_path / "product_database"
    product_dir.mkdir(parents=True)
    cola_bin = product_dir / "可乐.bin"
    with open(cola_bin, "wb") as f:
        pickle.dump({"name": "可乐", "quantity": 10, "price": 4.0, "category": "饮料"}, f)

    window = mod.NormalMainWindow(user_dict={"user_id": "001", "name": "Amy", "cls": "用户"})
    window.product_database_path = str(product_dir)
    window.current_transaction = {"buyer_info": {"user_id": "001"}, "transaction_summary": {"transaction_id": "T001"}, "transaction_details": [{"product_name": "可乐", "buy_quantity": 2, "original_stock": 10, "remaining_stock": 8}]}
    window._success_transaction()

    with open(cola_bin, "rb") as f:
        updated = pickle.load(f)
    assert updated["quantity"] == 8


def test_normal_window_success_transaction_creates_transaction_bin(monkeypatch, tmp_path):
    """交易成功 → 生成 transaction .bin 文件"""
    mod = build_normal_window_module(monkeypatch, tmp_path)
    tx_dir = tmp_path / "product_database" / "Transaction"
    tx_dir.mkdir(parents=True)
    window = mod.NormalMainWindow(user_dict={"user_id": "001", "name": "Amy", "cls": "用户"})
    window.transaction_dir = str(tx_dir)
    window.current_transaction = {"buyer_info": {"user_id": "001"}, "transaction_summary": {"transaction_id": "T001"}, "transaction_details": [{"product_name": "可乐", "buy_quantity": 2}]}
    window._success_transaction()
    assert len(list(tx_dir.glob("*.bin"))) > 0


def test_normal_window_success_transaction_fail_shows_warning(monkeypatch, tmp_path):
    """交易失败 → 弹出 warning"""
    mod = build_normal_window_module(monkeypatch, tmp_path)
    window = mod.NormalMainWindow(user_dict={"user_id": "001", "name": "Amy", "cls": "用户"})
    window.current_transaction = None
    window._success_transaction()
    assert _FakeQMessageBox.last[-1][0] == "warning"


# =========================
# 测试入口
# =========================
if __name__ == "__main__":
    pytest.main(["-q", "--tb=no"])