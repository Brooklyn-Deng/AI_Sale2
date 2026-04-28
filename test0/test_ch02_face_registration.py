from tests._chapter_utils import read_source


def test_ch02_camera_controls_and_thread_exist():
    src = read_source("face_registration_logic.py")
    assert "class _CameraDetectThread" in src
    assert "def on_open_camera" in src
    assert "def on_close_camera" in src
    assert "def on_take_picture" in src


def test_ch02_registration_validation_and_save_exist():
    src = read_source("face_registration_logic.py")
    assert "def on_save_data" in src
    assert "if not (user_id and user_name and user_tele)" in src
    assert "if self.real_face_feature is None" in src
    assert "def _local_save" in src
    assert '"user_id": user_id' in src
    assert '"feature": pickle.dumps(feature)' in src

