from tests._chapter_utils import read_source


def test_ch06_yolo_entry_and_model_load_exist():
    src = read_source("sys_normal_logic.py")
    assert "def detect_with_yolo" in src
    assert "self.model = YOLO" in src
    assert "best.pt" in src


def test_ch06_detection_result_rendering_exists():
    src = read_source("sys_normal_logic.py")
    assert "results[0].plot()" in src
    assert "self._get_detection_info" in src
    assert "self.label_rec.setPixmap" in src
    assert "YOLO" in src

