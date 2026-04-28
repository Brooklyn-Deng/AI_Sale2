import importlib
import sys
import types


class _FakeSignal:
    def __init__(self):
        self._slots = []

    def connect(self, fn):
        self._slots.append(fn)


class _FakeScreenRect:
    def width(self):
        return 1920

    def height(self):
        return 1080


class _FakeScreen:
    def availableGeometry(self):
        return _FakeScreenRect()


class _FakeQApplication:
    @staticmethod
    def primaryScreen():
        return _FakeScreen()


class _FakeWindow:
    def __init__(self, *args, **kwargs):
        self.closed = _FakeSignal()
        self._visible = False
        self.moved = None
        self.title = None

    def isVisible(self):
        return self._visible

    def frameGeometry(self):
        return _FakeScreenRect()

    def move(self, x, y):
        self.moved = (x, y)

    def show(self):
        self._visible = True

    def setWindowTitle(self, title):
        self.title = title


class _FakeLoginForm:
    def __init__(self):
        self.closed_called = False

    def close(self):
        self.closed_called = True


def _install_stub_modules(monkeypatch):
    # Stub heavy dependency modules imported by main.py
    m_face_recog = types.ModuleType("face_recognition_logic")
    m_face_recog.FaceRecognitionWindow = _FakeWindow
    monkeypatch.setitem(sys.modules, "face_recognition_logic", m_face_recog)

    m_face_reg = types.ModuleType("face_registration_logic")
    m_face_reg.FaceRegistrationWindow = _FakeWindow
    monkeypatch.setitem(sys.modules, "face_registration_logic", m_face_reg)

    m_admin = types.ModuleType("sys_admin_logic")
    m_admin.FaceInfoAttendanceRegistration = _FakeWindow
    monkeypatch.setitem(sys.modules, "sys_admin_logic", m_admin)

    m_normal = types.ModuleType("sys_normal_logic")
    m_normal.NormalMainWindow = _FakeWindow
    monkeypatch.setitem(sys.modules, "sys_normal_logic", m_normal)

    # ui_py package and submodules
    ui_pkg = types.ModuleType("ui_py")
    monkeypatch.setitem(sys.modules, "ui_py", ui_pkg)

    m_ui_reg = types.ModuleType("ui_py.face_Registration")
    m_ui_reg.Ui_Registration = object
    monkeypatch.setitem(sys.modules, "ui_py.face_Registration", m_ui_reg)

    m_ui_normal = types.ModuleType("ui_py.sys_normal")
    m_ui_normal.Ui_MainWindow_normal = object
    monkeypatch.setitem(sys.modules, "ui_py.sys_normal", m_ui_normal)

    m_ui_admin = types.ModuleType("ui_py.sys_admin")
    m_ui_admin.Ui_MainWindow_admin = object
    monkeypatch.setitem(sys.modules, "ui_py.sys_admin", m_ui_admin)


def _build_window(main_mod):
    win = main_mod.MainLoginWindow.__new__(main_mod.MainLoginWindow)
    win.sys_admin = None
    win.sys_normal = None
    win.login_form = _FakeLoginForm()
    win.hide_called = False

    def _hide():
        win.hide_called = True

    win.hide = _hide
    return win


def test_recognize_success_routes_admin(monkeypatch):
    _install_stub_modules(monkeypatch)
    main_mod = importlib.import_module("main")
    monkeypatch.setattr(main_mod, "QApplication", _FakeQApplication)
    monkeypatch.setattr(main_mod.QMessageBox, "information", lambda *args, **kwargs: None)

    win = _build_window(main_mod)
    win.on_recognize_success({"name": "王海希", "user_id": "001", "cls": "管理员"})

    assert win.hide_called is True
    assert win.login_form.closed_called is True
    assert win.sys_admin is not None
    assert win.sys_admin.isVisible() is True
    assert win.sys_normal is None


def test_recognize_success_routes_normal_user(monkeypatch):
    _install_stub_modules(monkeypatch)
    main_mod = importlib.import_module("main")
    monkeypatch.setattr(main_mod, "QApplication", _FakeQApplication)
    monkeypatch.setattr(main_mod.QMessageBox, "information", lambda *args, **kwargs: None)

    win = _build_window(main_mod)
    user = {"name": "测试用户", "user_id": "009", "cls": "普通用户"}
    win.on_recognize_success(user)

    assert win.hide_called is True
    assert win.login_form.closed_called is True
    assert win.sys_normal is not None
    assert win.sys_normal.isVisible() is True
    assert win.sys_admin is None
