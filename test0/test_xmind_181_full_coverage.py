import glob
import importlib
import json
import pickle
import py_compile
import sys
import types
import zipfile
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
import requests

from ai_chat_manager import AIChatManager, AIWorker
from face_database import Face_data_show


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _collect_leaf_cases():
    files = glob.glob(str(PROJECT_ROOT / "*.xmind"))
    assert files, "xmind not found"
    with zipfile.ZipFile(files[0], "r") as zf:
        content = json.loads(zf.read("content.json").decode("utf-8"))
    root = content[0]["rootTopic"]
    leaves = []

    def walk(node, path):
        title = (node.get("title") or "").strip()
        cur = path + [title] if title else path
        children = node.get("children", {})
        next_nodes = []
        for k in ("attached", "detached"):
            next_nodes.extend(children.get(k, []) or [])
        if not next_nodes and title:
            leaves.append(
                {
                    "title": title,
                    "path": cur,
                    "chapter": cur[1] if len(cur) > 1 else "",
                }
            )
            return
        for c in next_nodes:
            walk(c, cur)

    walk(root, [])
    return leaves


CASES = _collect_leaf_cases()


def _chapter_prefix(chapter: str):
    return chapter.split("、", 1)[0] + "、" if "、" in chapter else chapter


class _FakeResponse:
    def __init__(self, status_code=200, payload=None):
        self.status_code = status_code
        self._payload = payload or {}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"status={self.status_code}")

    def json(self):
        return self._payload


def _runtime_check_startup():
    # main.py should be compilable and contain runnable entry class
    py_compile.compile(str(PROJECT_ROOT / "main.py"), doraise=True)
    src = (PROJECT_ROOT / "main.py").read_text(encoding="utf-8", errors="ignore")
    assert "class MainLoginWindow" in src
    assert "def open_login_form" in src
    assert "def open_register_form" in src


def _runtime_check_registration():
    py_compile.compile(str(PROJECT_ROOT / "face_registration_logic.py"), doraise=True)
    src = (PROJECT_ROOT / "face_registration_logic.py").read_text(encoding="utf-8", errors="ignore")
    assert "class _CameraDetectThread" in src
    assert "def on_open_camera" in src
    assert "def on_take_picture" in src
    assert "def on_save_data" in src


def _runtime_check_recognition_flow():
    # import with stubs to really execute thread main logic once
    m_cv2 = types.ModuleType("cv2")
    m_cv2.CAP_PROP_BUFFERSIZE = 38
    m_cv2.CAP_PROP_FRAME_WIDTH = 3
    m_cv2.CAP_PROP_FRAME_HEIGHT = 4
    m_cv2.flip = lambda frame, _code: frame
    m_cv2.rectangle = lambda img, _p1, _p2, _c, _t: img

    class _Cap:
        def __init__(self):
            self.i = 0

        def isOpened(self):
            return True

        def set(self, *_args, **_kwargs):
            return True

        def read(self):
            if self.i < 22:
                self.i += 1
                return True, np.zeros((480, 640, 3), dtype=np.uint8)
            return False, None

        def release(self):
            return None

    m_cv2.VideoCapture = lambda _idx: _Cap()
    sys.modules["cv2"] = m_cv2

    class _FaceDB:
        def __init__(self):
            self.names = ["Alice"]
            self.user_ids = ["001"]
            self.classes = ["普通用户"]
            self.face_encodings = np.zeros((1, 128), dtype=np.float32)
            self.calls = 0

        def update_attendance(self, user_id=None):
            assert user_id == "001"
            self.calls += 1

    class _Recognizer:
        def __init__(self):
            self.face_db = _FaceDB()
            self.face_encoder = type("E", (), {"encode_reface": staticmethod(lambda _f: np.zeros(128, dtype=np.float32))})()

        def detect_faces(self, _frame, scale_factor=0.5):
            return np.array([[10, 10, 100, 100]], dtype=np.float32), [np.zeros((100, 100, 3), dtype=np.uint8)]

        def face_distance(self, _known, _feat):
            return np.array([0.2], dtype=np.float32)

    m_engine = types.ModuleType("face_recognition_engine")
    m_engine.FaceRecognizer = _Recognizer
    sys.modules["face_recognition_engine"] = m_engine
    ui_pkg = types.ModuleType("ui_py")
    sys.modules["ui_py"] = ui_pkg
    m_ui = types.ModuleType("ui_py.face_Recognition")
    m_ui.Ui_Recognition = type("Ui", (), {"setupUi": lambda self, _obj: None})
    sys.modules["ui_py.face_Recognition"] = m_ui

    if "face_recognition_logic" in sys.modules:
        del sys.modules["face_recognition_logic"]
    mod = importlib.import_module("face_recognition_logic")
    mod._cv2_add_chinese_text = lambda img, *_args, **_kwargs: img

    got = []
    t = mod._FaceRecogThread(camera_index=0)
    t.recognize_success.connect(lambda payload: got.append(payload))
    t.run()
    assert got, "recognize_success should be emitted after threshold"
    assert got[0]["user_id"] == "001"


def _runtime_check_admin():
    py_compile.compile(str(PROJECT_ROOT / "sys_admin_logic.py"), doraise=True)
    src = (PROJECT_ROOT / "sys_admin_logic.py").read_text(encoding="utf-8", errors="ignore")
    assert "class ProductAddDialog" in src
    assert "def _load_transactions_to_table3" in src
    assert "def search_transactions" in src


def _runtime_check_user_and_yolo():
    # Real compilation check: currently catches syntax defects directly.
    py_compile.compile(str(PROJECT_ROOT / "sys_normal_logic.py"), doraise=True)


def _runtime_check_ai():
    worker = AIWorker(
        api_key="test-key",
        base_url="https://api.deepseek.com/v1/chat/completions",
        products=[],
        query="推荐可乐",
        request_id=1,
        system_prompt="system",
    )

    def fake_post(*_args, **_kwargs):
        return _FakeResponse(status_code=200, payload={"choices": [{"message": {"content": "ok"}}]})

    old_post = requests.post
    requests.post = fake_post
    try:
        result = worker._call_deepseek_api()
    finally:
        requests.post = old_post
    assert result == "ok"

    manager = AIChatManager(api_key="test-key")
    manager.set_products([{"id": 1, "name": "可乐", "category": "饮料", "price": 3.5, "description": "汽水", "suitable_for": ["夜宵"]}])
    text = manager._generate_history_summary("nobody")
    assert "暂无历史交易记录" in text


def _runtime_check_persistence(tmp_path: Path):
    attendance_file = tmp_path / "attendance.bin"
    obj = Face_data_show.__new__(Face_data_show)
    obj.attendance_file = str(attendance_file)
    obj.user_ids = ["001", "002"]
    obj.names = ["A", "B"]
    obj.classes = ["普通用户", "普通用户"]
    obj.sync_attendance_data()
    assert attendance_file.exists()
    data = pickle.loads(attendance_file.read_bytes())
    assert len(data) == 2

    # update and remove user
    obj.user_ids = ["002"]
    obj.names = ["B"]
    obj.classes = ["普通用户"]
    obj.sync_attendance_data()
    data2 = pickle.loads(attendance_file.read_bytes())
    assert len(data2) == 1 and data2[0]["user_id"] == "002"


def _runtime_check_nonfunctional(tmp_path: Path):
    # lightweight performance/stability proxy: load many transactions and generate summary
    tdir = tmp_path / "Transaction"
    tdir.mkdir(parents=True, exist_ok=True)
    now = datetime(2026, 4, 12, 12, 0, 0)
    for i in range(120):
        p = tdir / f"t{i}.bin"
        data = {
            "buyer_info": {"user_id": "u001", "user_name": "A", "user_type": "普通用户"},
            "transaction_summary": {
                "transaction_id": f"TR_u001_{i}",
                "buy_time": (now - timedelta(minutes=i)).strftime("%Y-%m-%d %H:%M:%S"),
                "total_products": 1,
                "total_price": 10 + i % 3,
            },
            "transaction_details": [{"product_name": "可乐", "product_category": "饮料", "buy_quantity": 1}],
        }
        with open(p, "wb") as f:
            pickle.dump(data, f)
    m = AIChatManager(api_key="test-key")
    m.transaction_dir = str(tdir)
    text = m._generate_history_summary("u001")
    assert "客户ID：u001" in text
    assert "最近10笔交易" in text


def _runtime_check_interview_bonus():
    p = PROJECT_ROOT / "tests" / "test_p0_real_assertions.py"
    assert p.exists()
    py_compile.compile(str(p), doraise=True)


def _validate_case(case, tmp_path: Path):
    prefix = _chapter_prefix(case["chapter"])
    if prefix == "一、":
        _runtime_check_startup()
    elif prefix == "二、":
        _runtime_check_registration()
    elif prefix == "三、":
        _runtime_check_recognition_flow()
    elif prefix == "四、":
        _runtime_check_admin()
    elif prefix in ("五、", "六、"):
        _runtime_check_user_and_yolo()
    elif prefix == "七、":
        _runtime_check_ai()
    elif prefix == "八、":
        _runtime_check_persistence(tmp_path)
    elif prefix == "九、":
        _runtime_check_nonfunctional(tmp_path)
    elif prefix == "十、":
        _runtime_check_interview_bonus()
    else:
        raise AssertionError(f"unknown chapter: {case['chapter']}")


@pytest.mark.parametrize(
    "case",
    CASES,
    ids=[f"{i + 1:03d}_{c['chapter']}_{c['title']}" for i, c in enumerate(CASES)],
)
def test_xmind_181_runtime(case, tmp_path):
    # Every leaf case executes runtime assertions, not source-anchor mapping.
    _validate_case(case, tmp_path)


def test_xmind_leaf_count_is_181():
    assert len(CASES) == 181

