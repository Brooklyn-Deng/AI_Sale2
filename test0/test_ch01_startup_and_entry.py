from tests._chapter_utils import read_source


def test_ch01_main_entry_has_login_and_register_buttons():
    src = read_source("main.py")
    assert "open_login_form" in src
    assert "open_register_form" in src
    assert "登录系统" in src or "鐧诲綍绯荤粺" in src
    assert "新用户注册" in src or "鏂扮敤鎴锋敞鍐?" in src


def test_ch01_close_child_returns_main():
    src = read_source("main.py")
    assert "def show_main_login" in src
    assert "self.show()" in src
    assert "self.sys_admin = None" in src
    assert "self.sys_normal = None" in src

