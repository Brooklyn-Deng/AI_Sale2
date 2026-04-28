from tests._chapter_utils import read_source


def test_ch03_recognition_threshold_and_attendance_update_exist():
    src = read_source("face_recognition_logic.py")
    assert "required_count = 20" in src
    assert "self.no_face_threshold = 30" in src
    assert "update_attendance(user_id=user_id)" in src
    assert "self.recognize_success.emit" in src


def test_ch03_window_close_stops_thread():
    src = read_source("face_recognition_logic.py")
    assert "def closeEvent" in src
    assert "self.face_thread.stop()" in src or "self.face_thread.stop" in src

