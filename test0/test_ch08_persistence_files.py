import pickle

from face_database import Face_data_show


def _build_db(attendance_file, user_ids, names, classes):
    obj = Face_data_show.__new__(Face_data_show)
    obj.attendance_file = str(attendance_file)
    obj.user_ids = list(user_ids)
    obj.names = list(names)
    obj.classes = list(classes)
    return obj


def test_ch08_attendance_file_first_create(tmp_path):
    attendance_file = tmp_path / "attendance.bin"
    db = _build_db(attendance_file, ["001"], ["Alice"], ["普通用户"])
    db.sync_attendance_data()
    assert attendance_file.exists()
    data = pickle.loads(attendance_file.read_bytes())
    assert len(data) == 1
    assert data[0]["user_id"] == "001"


def test_ch08_attendance_remove_deleted_user(tmp_path):
    attendance_file = tmp_path / "attendance.bin"
    db = _build_db(attendance_file, ["001", "002"], ["A", "B"], ["普通用户", "普通用户"])
    db.sync_attendance_data()

    db.user_ids = ["002"]
    db.names = ["B"]
    db.classes = ["普通用户"]
    db.sync_attendance_data()

    data = pickle.loads(attendance_file.read_bytes())
    assert len(data) == 1
    assert data[0]["user_id"] == "002"

