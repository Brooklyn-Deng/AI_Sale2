import pickle
from pathlib import Path

from face_database import Face_data_show


def _build_face_db_stub(attendance_file: Path, user_ids, names, classes):
    obj = Face_data_show.__new__(Face_data_show)
    obj.attendance_file = str(attendance_file)
    obj.user_ids = list(user_ids)
    obj.names = list(names)
    obj.classes = list(classes)
    return obj


def _read_pickle(path: Path):
    with open(path, "rb") as f:
        return pickle.load(f)


def test_sync_attendance_add_update_remove(tmp_path):
    attendance_file = tmp_path / "attendance.bin"
    old_records = [
        {"user_id": "001", "name": "old_name", "cls": "old_cls", "is_arrived": "未签到", "arrival_time": ""},
        {"user_id": "999", "name": "to_delete", "cls": "x", "is_arrived": "未签到", "arrival_time": ""},
    ]
    with open(attendance_file, "wb") as f:
        pickle.dump(old_records, f)

    db = _build_face_db_stub(
        attendance_file=attendance_file,
        user_ids=["001", "002"],
        names=["Alice", "Bob"],
        classes=["普通用户", "普通用户"],
    )
    db.sync_attendance_data()

    records = _read_pickle(attendance_file)
    assert len(records) == 2
    assert {r["user_id"] for r in records} == {"001", "002"}
    by_id = {r["user_id"]: r for r in records}
    assert by_id["001"]["name"] == "Alice"
    assert by_id["001"]["cls"] == "普通用户"
    assert by_id["002"]["is_arrived"] == "未签到"
    assert by_id["002"]["arrival_time"] == ""


def test_sync_attendance_tolerates_corrupted_file(tmp_path):
    attendance_file = tmp_path / "attendance.bin"
    attendance_file.write_bytes(b"not-a-pickle")

    db = _build_face_db_stub(
        attendance_file=attendance_file,
        user_ids=["u100"],
        names=["Tester"],
        classes=["普通用户"],
    )
    db.sync_attendance_data()

    records = _read_pickle(attendance_file)
    assert len(records) == 1
    assert records[0]["user_id"] == "u100"


def test_update_attendance_file_delete_user(tmp_path):
    attendance_file = tmp_path / "attendance.bin"
    db = _build_face_db_stub(
        attendance_file=attendance_file,
        user_ids=[],
        names=[],
        classes=[],
    )
    db.update_attendance_file(
        attendance_data=[
            {"user_id": "001", "name": "A", "cls": "普通用户", "is_arrived": "未签到", "arrival_time": ""},
            {"user_id": "002", "name": "B", "cls": "普通用户", "is_arrived": "未签到", "arrival_time": ""},
        ]
    )

    left = db.update_attendance_file(user_id="001", delete=True)
    assert len(left) == 1
    assert left[0]["user_id"] == "002"
