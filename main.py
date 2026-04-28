import sys
from PyQt5.QtWidgets import (QApplication, QMainWindow, QPushButton,
                             QVBoxLayout, QHBoxLayout, QWidget, QLabel,
                             QFrame, QSpacerItem, QSizePolicy, QMessageBox)
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QFont, QIcon
from face_recognition_logic import FaceRecognitionWindow  # 人脸识别业务逻辑类
from ui_py.face_Registration import Ui_Registration  # 注册界面UI类
from ui_py.sys_normal import Ui_MainWindow_normal
from ui_py.sys_admin import Ui_MainWindow_admin
from face_registration_logic import FaceRegistrationWindow  # 人脸识别业务逻辑类
from sys_admin_logic import FaceInfoAttendanceRegistration
from sys_normal_logic import NormalMainWindow


class LoginForm(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("用户登录")
        self.setGeometry(300, 300, 400, 300)
        layout = QVBoxLayout()
        layout.addWidget(QLabel("登录界面 - 此处为示例", alignment=Qt.AlignCenter))
        self.setLayout(layout)


class RegisterForm(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("用户注册")
        self.setGeometry(300, 300, 400, 300)
        layout = QVBoxLayout()
        layout.addWidget(QLabel("注册界面 - 此处为示例", alignment=Qt.AlignCenter))
        self.setLayout(layout)


class MainLoginWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.initUI()
        # 初始化子窗口引用
        self.login_form = None
        self.register_form = None
        self.sys_admin = None
        self.sys_normal = None

    def initUI(self):
        # 窗口基础配置
        self.setWindowTitle('智能零售管理系统')
        self.setGeometry(100, 100, 800, 600)  # 初始默认位置（后续会被居中逻辑覆盖）
        self.setMinimumSize(600, 500)

        # 中心部件与布局
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)
        main_layout.setContentsMargins(50, 50, 50, 50)

        # 标题
        title_label = QLabel("智能零售管理系统")
        title_font = QFont("SimHei", 24, QFont.Bold)
        title_label.setFont(title_font)
        title_label.setAlignment(Qt.AlignCenter)
        title_label.setStyleSheet("margin: 30px 0px; color: #2c3e50;")
        main_layout.addWidget(title_label)

        # 分隔线
        line = QFrame()
        line.setFrameShape(QFrame.HLine)
        line.setFrameShadow(QFrame.Sunken)
        line.setStyleSheet("margin: 20px 0px;")
        main_layout.addWidget(line)

        # 说明文字
        desc_label = QLabel("请选择操作类型")
        desc_font = QFont("SimHei", 14)
        desc_label.setFont(desc_font)
        desc_label.setAlignment(Qt.AlignCenter)
        desc_label.setStyleSheet("margin: 20px 0px; color: #34495e;")
        main_layout.addWidget(desc_label)

        # 间隔器（撑开垂直空间）
        main_layout.addItem(QSpacerItem(20, 40, QSizePolicy.Minimum, QSizePolicy.Expanding))

        # 按钮布局
        button_layout = QHBoxLayout()
        button_layout.setSpacing(40)

        # 登录按钮
        self.login_btn = QPushButton("登录系统")
        self.login_btn.setFont(QFont("SimHei", 12))
        self.login_btn.setMinimumSize(150, 50)
        self.login_btn.setStyleSheet("""
            QPushButton {background-color: #3498db; color: white; border-radius: 8px; padding: 10px;}
            QPushButton:hover {background-color: #2980b9;}
            QPushButton:pressed {background-color: #2471a3;}
        """)
        self.login_btn.clicked.connect(self.open_login_form)
        button_layout.addWidget(self.login_btn)

        # 注册按钮
        self.register_btn = QPushButton("新用户注册")
        self.register_btn.setFont(QFont("SimHei", 12))
        self.register_btn.setMinimumSize(150, 50)
        self.register_btn.setStyleSheet("""
            QPushButton {background-color: #2ecc71; color: white; border-radius: 8px; padding: 10px;}
            QPushButton:hover {background-color: #27ae60;}
            QPushButton:pressed {background-color: #219653;}
        """)
        self.register_btn.clicked.connect(self.open_register_form)
        button_layout.addWidget(self.register_btn)

        button_layout_widget = QWidget()
        button_layout_widget.setLayout(button_layout)
        main_layout.addWidget(button_layout_widget, alignment=Qt.AlignCenter)

        # 间隔器（撑开垂直空间）
        main_layout.addItem(QSpacerItem(20, 40, QSizePolicy.Minimum, QSizePolicy.Expanding))

        # 底部信息
        footer_label = QLabel("© 2025 智能零售管理系统 Demo版本")
        footer_label.setFont(QFont("SimHei", 10))
        footer_label.setAlignment(Qt.AlignCenter)
        footer_label.setStyleSheet("margin: 20px 0px; color: #7f8c8d;")
        main_layout.addWidget(footer_label)

        # 初始化子窗口引用
        self.login_form = None
        self.register_form = None
        self.sys_normal = None
        self.sys_admin = None

        # --------------------- 主窗口居中逻辑 ---------------------
        screen = QApplication.primaryScreen()
        screen_rect = screen.availableGeometry()  # 屏幕可用区域（自动避开任务栏）
        window_rect = self.frameGeometry()  # 主窗口自身的尺寸和位置
        # 计算居中坐标：屏幕宽高的一半 - 窗口宽高的一半
        center_x = (screen_rect.width() - window_rect.width()) // 2
        center_y = (screen_rect.height() - window_rect.height()) // 2
        self.move(center_x, center_y)  # 将主窗口移动到居中位置

    def on_recognize_success(self, info_dict):
        if not self.sys_admin or not self.sys_admin.isVisible():
            #关闭其他界面
            self.hide()
            self.login_form.close()
            # if info_dict['cls'] == '管理员':
            if info_dict['name'] == '王海希':
                # self.sys_admin = QMainWindow()
                self.sys_admin = FaceInfoAttendanceRegistration()
                self.sys_admin.closed.connect(self.show_main_login)

                # 注册窗口居中逻辑
                screen = QApplication.primaryScreen()
                screen_rect = screen.availableGeometry()
                window_rect = self.sys_admin.frameGeometry()
                center_x = (screen_rect.width() - window_rect.width()) // 2
                center_y = (screen_rect.height() - window_rect.height()) // 2
                self.sys_admin.move(center_x, center_y)

                self.sys_admin.show()
            else:
                self.sys_normal = NormalMainWindow(user_dict=info_dict)
                # ui = Ui_MainWindow_normal()
                # ui.setupUi(self.sys_normal)
                self.sys_normal.setWindowTitle("智能零售系统")
                self.sys_normal.closed.connect(self.show_main_login)

                # 注册窗口居中逻辑
                screen = QApplication.primaryScreen()
                screen_rect = screen.availableGeometry()
                window_rect = self.sys_normal.frameGeometry()
                center_x = (screen_rect.width() - window_rect.width()) // 2
                center_y = (screen_rect.height() - window_rect.height()) // 2
                self.sys_normal.move(center_x, center_y)

                self.sys_normal.show()
            # QMessageBox.information(self, "提示", "亲爱的 %s%s" % (info_dict['name'], info_dict['cls']), "欢迎您!")
            message = "亲爱的 {}{}，欢迎您!".format(info_dict['name'], info_dict['cls'])
            QMessageBox.information(
                self,
                "提示",
                message,
                QMessageBox.Ok | QMessageBox.Cancel,  # 显式指定"确定"和"取消"按钮
                QMessageBox.Ok  # 默认选中"确定"按钮
            )

    # 新增：子窗口关闭后显示主登录窗口的方法
    def show_main_login(self):
        self.show()  # 重新显示主登录窗口
        self.sys_admin = None  # 重置管理员窗口引用
        self.sys_normal = None  # 重置普通用户窗口引用

    def open_register_form(self):
        """打开注册界面（同时让注册窗口居中）"""
        if not self.register_form or not self.register_form.isVisible():
            self.register_form = FaceRegistrationWindow()
            # ui = Ui_Registration()
            # ui.setupUi(self.register_form)
            self.register_form.setWindowTitle("人脸识别注册")

            # 注册窗口居中逻辑
            screen = QApplication.primaryScreen()
            screen_rect = screen.availableGeometry()
            window_rect = self.register_form.frameGeometry()
            center_x = (screen_rect.width() - window_rect.width()) // 2
            center_y = (screen_rect.height() - window_rect.height()) // 2
            self.register_form.move(center_x, center_y)

            self.register_form.show()
    def open_login_form(self):
        """打开人脸识别登录界面（同时让子窗口居中）"""
        if not self.login_form or not self.login_form.isVisible():
            self.login_form = FaceRecognitionWindow()
            self.login_form.face_thread.recognize_success.connect(self.on_recognize_success)
            self.login_form.setWindowTitle("人脸识别登录")

            # 子窗口居中逻辑
            screen = QApplication.primaryScreen()
            screen_rect = screen.availableGeometry()
            window_rect = self.login_form.frameGeometry()
            center_x = (screen_rect.width() - window_rect.width()) // 2
            center_y = (screen_rect.height() - window_rect.height()) // 2
            self.login_form.move(center_x, center_y)

            self.login_form.show()


if __name__ == '__main__':
    app = QApplication(sys.argv)
    app.setFont(QFont("SimHei"))  # 确保中文正常显示
    window = MainLoginWindow()
    window.show()
    sys.exit(app.exec_())