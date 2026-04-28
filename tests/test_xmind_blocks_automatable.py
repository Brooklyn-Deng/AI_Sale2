"""
XMind 分块补充测试。

这个文件不是把 XMind 里所有用例都自动化，而是挑选“适合自动化、稳定、优先级高”的点。

当前覆盖：
1. 二、人脸注册模块
   - ID 重复时禁止保存。
   - 正常保存时生成用户 bin 文件。
   - 用户 bin 里的 user_id/name/tele/cls/feature 等字段结构正确。
2. 六、YOLO商品识别
   - 模型文件不存在时，能在加载模型前直接抛 FileNotFoundError。
   - 图片文件不存在时，能在执行识别前直接抛 FileNotFoundError。

没有写进自动化的原因：
- 摄像头打开、真实人脸框选、弱光/遮挡、多摄像头兼容等依赖硬件和现场环境，
  更适合你手动测试或做专项集成测试。
- 真实 YOLO 框选效果依赖模型和图片，后续可以再用固定图片补集成测试。
"""

import importlib
import pickle
import sys
import types
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ==============================
# XMind 分块补充测试（可自动化部分）
# 目标：只测稳定、易自动化的核心逻辑
# ==============================


def _import_face_registration_logic_with_stubs(monkeypatch):
    """
    为 face_registration_logic 提供最小依赖桩，避免真实 UI/摄像头/模型加载。
    这样我们可以只测试“输入校验、本地保存”这些高价值逻辑。
    """

    # ---- PyQt5 桩 ----
    # face_registration_logic 导入时会加载 PyQt5。
    # 这里用最小 fake 模块替代真实 PyQt，避免测试弹窗或依赖桌面环境。
    pyqt5 = types.ModuleType("PyQt5")

    qtcore = types.ModuleType("PyQt5.QtCore")
    qtcore.QThread = object
    qtcore.pyqtSignal = lambda *_a, **_k: object()

    class _FakeQt:
        KeepAspectRatio = 1
        SmoothTransformation = 2
        WindowMaximizeButtonHint = 4
        AlignCenter = 8

    qtcore.Qt = _FakeQt

    class _FakeTimer:
        def setSingleShot(self, *_a):
            return None

        @property
        def timeout(self):
            return self

        def connect(self, *_a):
            return None

        def start(self, *_a):
            return None

    qtcore.QTimer = _FakeTimer

    qtgui = types.ModuleType("PyQt5.QtGui")
    qtgui.QImage = object
    qtgui.QPixmap = object
    qtgui.QFont = object

    qtwidgets = types.ModuleType("PyQt5.QtWidgets")
    qtwidgets.QMainWindow = type("QMainWindow", (), {})

    class _FakeMessageBox:
        """模拟 QMessageBox，只保留业务代码会调用的方法。"""

        Warning = 1

        def __init__(self, *_a, **_k):
            self.text_value = ""

        def setWindowTitle(self, *_a):
            return None

        def setIcon(self, *_a):
            return None

        def setText(self, text):
            self.text_value = text

        def show(self):
            return None

    qtwidgets.QMessageBox = _FakeMessageBox
    qtwidgets.QApplication = type("QApplication", (), {"instance": staticmethod(lambda: None)})
    qtwidgets.QInputDialog = object
    qtwidgets.QHeaderView = object
    qtwidgets.QLineEdit = object
    qtwidgets.QTableWidgetItem = object

    monkeypatch.setitem(sys.modules, "PyQt5", pyqt5)
    monkeypatch.setitem(sys.modules, "PyQt5.QtCore", qtcore)
    monkeypatch.setitem(sys.modules, "PyQt5.QtGui", qtgui)
    monkeypatch.setitem(sys.modules, "PyQt5.QtWidgets", qtwidgets)

    # ---- 其它外部依赖桩 ----
    # 注册逻辑还依赖 MTCNN、Facenet、UI 文件、cv2。
    # 这些都不是本测试的目标，所以统一替换成轻量 fake。
    det_pkg = types.ModuleType("detection")
    det_face = types.ModuleType("detection.face_detect")
    det_face.MTCNN = lambda *_a, **_k: object()
    monkeypatch.setitem(sys.modules, "detection", det_pkg)
    monkeypatch.setitem(sys.modules, "detection.face_detect", det_face)

    facer = types.ModuleType("facenet_recognizer")

    class _DefaultRecognizer:
        def __init__(self):
            self.user_ids = []

    facer.Facenet_recognize = _DefaultRecognizer
    monkeypatch.setitem(sys.modules, "facenet_recognizer", facer)

    fre = types.ModuleType("face_recognition_engine")
    fre.Face_Encoding = lambda *_a, **_k: object()
    monkeypatch.setitem(sys.modules, "face_recognition_engine", fre)

    ui_pkg = types.ModuleType("ui_py")
    ui_reg = types.ModuleType("ui_py.face_Registration")
    ui_reg.Ui_Registration = type("Ui_Registration", (), {"setupUi": lambda *_a, **_k: None})
    monkeypatch.setitem(sys.modules, "ui_py", ui_pkg)
    monkeypatch.setitem(sys.modules, "ui_py.face_Registration", ui_reg)

    cv2_mod = types.ModuleType("cv2")
    cv2_mod.resize = lambda img, _size: img
    monkeypatch.setitem(sys.modules, "cv2", cv2_mod)

    if "face_registration_logic" in sys.modules:
        del sys.modules["face_registration_logic"]
    return importlib.import_module("face_registration_logic")


def test_block_b_face_registration_rejects_duplicate_user_id(monkeypatch, tmp_path):
    """
    XMind B 人脸注册：REG-009（重复 user_id 保存）
    自动化点：_local_save 的重复 ID 拦截逻辑
    """

    mod = _import_face_registration_logic_with_stubs(monkeypatch)

    class _RecognizerDup:
        """模拟本地人脸库中已经存在 user_id=1001。"""

        def __init__(self):
            self.user_ids = ["1001"]

    monkeypatch.setattr(mod.facenet_recognizer, "Facenet_recognize", _RecognizerDup)

    win = mod.FaceRegistrationWindow.__new__(mod.FaceRegistrationWindow)
    # 不走真实窗口 __init__，只补 _local_save 需要的保存目录。
    win.face_db_dir = str(tmp_path)

    result = mod.FaceRegistrationWindow._local_save(
        win,
        user_id="1001",
        name="张三",
        tele="13800138000",
        feature=[0.1, 0.2],
        image=[[1, 2], [3, 4]],
    )

    assert result == "该标识码用户已存在！"


def test_block_b_face_registration_local_save_success_writes_schema(monkeypatch, tmp_path):
    """
    XMind B 人脸注册：REG-008（正常保存用户）
    自动化点：_local_save 成功落盘与核心字段结构
    """

    mod = _import_face_registration_logic_with_stubs(monkeypatch)

    class _RecognizerEmpty:
        """模拟本地人脸库为空，允许保存新用户。"""

        def __init__(self):
            self.user_ids = []

    monkeypatch.setattr(mod.facenet_recognizer, "Facenet_recognize", _RecognizerEmpty)

    win = mod.FaceRegistrationWindow.__new__(mod.FaceRegistrationWindow)
    # 使用 tmp_path 隔离测试数据，避免污染项目真实 face_database。
    win.face_db_dir = str(tmp_path)

    result = mod.FaceRegistrationWindow._local_save(
        win,
        user_id="1002",
        name="李四",
        tele="13900139000",
        feature=[0.3, 0.4],
        image=[[10, 20], [30, 40]],
    )

    assert result == 1

    bin_path = tmp_path / "1002.bin"
    assert bin_path.exists()

    data = pickle.loads(bin_path.read_bytes())
    # 这里断言的是面试最容易讲清楚的数据契约：
    # 保存后的用户文件必须能回溯到用户 ID、姓名、电话、身份和特征。
    assert data["user_id"] == "1002"
    assert data["name"] == "李四"
    assert data["tele"] == "13900139000"
    assert data["cls"] == "用户"
    assert isinstance(data["feature"], (bytes, bytearray))


def test_block_f_yolo_predict_model_file_missing_raises(monkeypatch):
    """
    XMind F YOLO：YOL-004（模型缺失）
    自动化点：在真正加载模型前即触发文件校验异常。
    """

    ultra = types.ModuleType("ultralytics")
    # YOLO 被替换成 fake，确保测试只验证“文件不存在的前置校验”，不会加载真实模型。
    ultra.YOLO = lambda *_a, **_k: object()
    monkeypatch.setitem(sys.modules, "ultralytics", ultra)
    monkeypatch.setitem(sys.modules, "cv2", types.ModuleType("cv2"))

    if "yolo_predict" in sys.modules:
        del sys.modules["yolo_predict"]
    mod = importlib.import_module("yolo_predict")

    with pytest.raises(FileNotFoundError) as exc_info:
        mod.yolo11_predict(model_path="not_exists.pt", image_path="image.jpg")

    # 业务代码里的中文提示存在乱码，所以这里断言缺失路径，更稳定。
    assert "not_exists.pt" in str(exc_info.value)


def test_block_f_yolo_predict_image_file_missing_raises(monkeypatch, tmp_path):
    """
    XMind F YOLO：YOL-001 的前置校验（无可检测输入）
    自动化点：模型路径存在但图片不存在时，抛出图片缺失异常。
    """

    ultra = types.ModuleType("ultralytics")
    ultra.YOLO = lambda *_a, **_k: object()
    monkeypatch.setitem(sys.modules, "ultralytics", ultra)
    monkeypatch.setitem(sys.modules, "cv2", types.ModuleType("cv2"))

    if "yolo_predict" in sys.modules:
        del sys.modules["yolo_predict"]
    mod = importlib.import_module("yolo_predict")

    model_path = tmp_path / "best.pt"
    # 先创建一个假的模型文件，让流程走到“图片不存在”这个分支。
    model_path.write_bytes(b"fake-model")

    with pytest.raises(FileNotFoundError) as exc_info:
        mod.yolo11_predict(model_path=str(model_path), image_path="not_exists.jpg")

    # 同样断言缺失图片路径，而不是依赖中文错误文案。
    assert "not_exists.jpg" in str(exc_info.value)
