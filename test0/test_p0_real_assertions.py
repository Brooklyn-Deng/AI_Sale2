import importlib
import sys
import types
from pathlib import Path

import numpy as np


def _install_face_recog_stubs(monkeypatch, recognizer_cls):
    m_cv2 = types.ModuleType("cv2")
    m_cv2.CAP_PROP_BUFFERSIZE = 38
    m_cv2.CAP_PROP_FRAME_WIDTH = 3
    m_cv2.CAP_PROP_FRAME_HEIGHT = 4
    m_cv2.flip = lambda frame, _code: frame
    m_cv2.rectangle = lambda img, _p1, _p2, _color, _thick: img
    monkeypatch.setitem(sys.modules, "cv2", m_cv2)

    m_engine = types.ModuleType("face_recognition_engine")
    m_engine.FaceRecognizer = recognizer_cls
    monkeypatch.setitem(sys.modules, "face_recognition_engine", m_engine)

    ui_pkg = types.ModuleType("ui_py")
    monkeypatch.setitem(sys.modules, "ui_py", ui_pkg)
    m_ui = types.ModuleType("ui_py.face_Recognition")
    m_ui.Ui_Recognition = type("Ui_Recognition", (), {"setupUi": lambda self, _obj: None})
    monkeypatch.setitem(sys.modules, "ui_py.face_Recognition", m_ui)

    if "face_recognition_logic" in sys.modules:
        del sys.modules["face_recognition_logic"]
    return importlib.import_module("face_recognition_logic")


class _FakeCap:
    def __init__(self, total_frames):
        self.total_frames = total_frames
        self.i = 0

    def isOpened(self):
        return True

    def set(self, *_args, **_kwargs):
        return True

    def read(self):
        if self.i < self.total_frames:
            self.i += 1
            return True, np.zeros((480, 640, 3), dtype=np.uint8)
        return False, None

    def release(self):
        return None


def test_p0_face_login_main_flow_signs_in_after_threshold(monkeypatch):
    class FakeFaceDB:
        def __init__(self):
            self.names = ["Alice"]
            self.user_ids = ["001"]
            self.classes = ["普通用户"]
            self.face_encodings = np.zeros((1, 128), dtype=np.float32)
            self.update_calls = 0

        def update_attendance(self, user_id=None):
            assert user_id == "001"
            self.update_calls += 1

    class FakeFaceRecognizer:
        last = None

        def __init__(self):
            FakeFaceRecognizer.last = self
            self.face_db = FakeFaceDB()
            self.face_encoder = type("Enc", (), {"encode_reface": staticmethod(lambda _f: np.zeros(128, dtype=np.float32))})()

        def detect_faces(self, _frame, scale_factor=0.5):
            return np.array([[10, 10, 100, 100]], dtype=np.float32), [np.zeros((100, 100, 3), dtype=np.uint8)]

        def face_distance(self, _known, _feat):
            return np.array([0.2], dtype=np.float32)

    mod = _install_face_recog_stubs(monkeypatch, FakeFaceRecognizer)
    monkeypatch.setattr(mod.cv2, "VideoCapture", lambda _idx: _FakeCap(total_frames=25), raising=False)
    monkeypatch.setattr(mod, "_cv2_add_chinese_text", lambda img, *_args, **_kwargs: img)

    events = []
    t = mod._FaceRecogThread(camera_index=0)
    t.recognize_success.connect(lambda payload: events.append(payload))
    t.run()

    assert FakeFaceRecognizer.last.face_db.update_calls == 1
    assert len(events) == 1
    assert events[0]["user_id"] == "001"


def test_p0_face_login_can_sign_in_again_after_no_face_reset(monkeypatch):
    class FakeFaceDB:
        def __init__(self):
            self.names = ["Alice"]
            self.user_ids = ["001"]
            self.classes = ["普通用户"]
            self.face_encodings = np.zeros((1, 128), dtype=np.float32)
            self.update_calls = 0

        def update_attendance(self, user_id=None):
            assert user_id == "001"
            self.update_calls += 1

    class FakeFaceRecognizer:
        last = None

        def __init__(self):
            FakeFaceRecognizer.last = self
            self.face_db = FakeFaceDB()
            self.face_encoder = type("Enc", (), {"encode_reface": staticmethod(lambda _f: np.zeros(128, dtype=np.float32))})()
            self.frame_idx = 0

        def detect_faces(self, _frame, scale_factor=0.5):
            i = self.frame_idx
            self.frame_idx += 1
            if i < 20:
                return np.array([[10, 10, 100, 100]], dtype=np.float32), [np.zeros((100, 100, 3), dtype=np.uint8)]
            if 20 <= i < 51:  # 31 frames no face -> exceed threshold 30, reset signed state
                return None, []
            if 51 <= i < 71:
                return np.array([[10, 10, 100, 100]], dtype=np.float32), [np.zeros((100, 100, 3), dtype=np.uint8)]
            return None, []

        def face_distance(self, _known, _feat):
            return np.array([0.2], dtype=np.float32)

    mod = _install_face_recog_stubs(monkeypatch, FakeFaceRecognizer)
    monkeypatch.setattr(mod.cv2, "VideoCapture", lambda _idx: _FakeCap(total_frames=80), raising=False)
    monkeypatch.setattr(mod, "_cv2_add_chinese_text", lambda img, *_args, **_kwargs: img)

    events = []
    t = mod._FaceRecogThread(camera_index=0)
    t.recognize_success.connect(lambda payload: events.append(payload))
    t.run()

    assert FakeFaceRecognizer.last.face_db.update_calls == 2
    assert len(events) == 2


def test_p0_admin_privilege_is_name_based_risk():
    src = (Path(__file__).resolve().parent.parent / "main.py").read_text(encoding="utf-8", errors="ignore")
    assert "if info_dict['name'] == '王海希'" in src or 'if info_dict["name"] == "王海希"' in src


def test_p0_product_purchase_and_inventory_deduction_behavior_pending():
    src = (Path(__file__).resolve().parent.parent / "sys_normal_logic.py").read_text(encoding="utf-8", errors="ignore")
    assert "def _success_transaction" in src
    assert 'product_info["quantity"] = remaining_qty' in src
    assert "pickle.dump(product_info, f)" in src
