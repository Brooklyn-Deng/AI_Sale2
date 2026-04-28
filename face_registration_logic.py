from PyQt5.QtCore import QThread, pyqtSignal, Qt, QTimer
from PyQt5.QtGui import QImage, QPixmap, QFont
from PyQt5.QtWidgets import QMainWindow, QMessageBox, QInputDialog, QHeaderView, QLineEdit, QTableWidgetItem
import cv2
import numpy as np
import os
import shutil
import pickle

import time
from ui_py.face_Registration import Ui_Registration  # 原始UI类（不修改）
from detection.face_detect import MTCNN
import facenet_recognizer
from face_recognition_engine import Face_Encoding
from PyQt5.QtWidgets import QApplication  # 关键：导入QApplication类


# 1. 内部工具函数（私有，仅类内部使用，不对外暴露）
def _cv2_to_qimage(cv2_img, scale_to_width=None, scale_to_height=None):
    """
    内部工具：将OpenCV的BGR图像转为PyQt的QImage（适配UI显示）
    :param cv2_img: OpenCV读取的BGR图像（np.ndarray）
    :param scale_to_width: 缩放目标宽度（可选）
    :param scale_to_height: 缩放目标高度（可选）
    :return: 处理后的QImage
    """
    if cv2_img is None:
        return QImage()

    # BGR转RGB（PyQt仅支持RGB格式）
    rgb_img = cv2.cvtColor(cv2_img, cv2.COLOR_BGR2RGB)
    h, w, c = rgb_img.shape
    q_img = QImage(rgb_img.data, w, h, w * c, QImage.Format_RGB888)

    # 可选缩放（适配label大小）
    if scale_to_width and scale_to_height:
        q_img = q_img.scaled(scale_to_width, scale_to_height, Qt.KeepAspectRatio, Qt.SmoothTransformation)
    return q_img


def _face_detect(face_detector, cv2_img):
    """
    内部工具：封装人脸检测逻辑（复用原代码face_detect_demo）
    :param face_detector: MTCNN检测器实例
    :param cv2_img: 待检测的OpenCV图像
    :return: (处理后图像, 人脸区域图像) 或 (None, None)（未检测到人脸）
    """
    try:
        boxes = face_detector.infer_image(cv2_img)
        img_copy = cv2_img.copy()

        if boxes is not None and boxes.shape[0] > 0:
            # 取第一个检测到的人脸（录入场景默认单人脸）
            bbox = boxes[0, :4]
            corpbbox = [int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])]
            # 绘制人脸框
            cv2.rectangle(img_copy, (corpbbox[0], corpbbox[1]), (corpbbox[2], corpbbox[3]), (255, 0, 0), 2)
            # 提取人脸区域
            face_area = img_copy[corpbbox[1]:corpbbox[3], corpbbox[0]:corpbbox[2]]
            return img_copy, face_area
        return None, None  # 未检测到人脸
    except Exception as e:
        print(f"内部人脸检测工具报错：{str(e)}")
        return None, None


# 2. 内部线程类（私有，处理耗时操作：摄像头读取、人脸检测，避免UI卡顿）
class _CameraDetectThread(QThread):
    """内部摄像头读取+人脸检测线程"""
    # 信号：传递「原始帧+检测后帧+人脸区域」（供UI更新）
    update_frame_signal = pyqtSignal(object, object, object)
    # 信号：传递错误信息（如摄像头打开失败）
    error_signal = pyqtSignal(str)

    def __init__(self, camera_index=0, face_detector=None):
        super().__init__()
        self.camera_index = camera_index
        self.face_detector = face_detector  # 外部传入检测器实例（避免重复初始化）
        self.running = False
        self.cap = None

    def run(self):
        """线程主逻辑：打开摄像头→读帧→人脸检测→发信号"""
        self.running = True
        # 初始化摄像头（低延迟配置）
        self.cap = cv2.VideoCapture(self.camera_index)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # 减少缓冲，降低延迟
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        if not self.cap.isOpened():
            self.error_signal.emit("无法打开摄像头，请检查设备连接")
            self.running = False
            return

        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                self.error_signal.emit("摄像头帧读取失败")
                break

            # 镜像翻转（显示更自然）
            frame_mirrored = cv2.flip(frame, 1)
            # 人脸检测（调用内部工具函数）
            detected_frame, face_area = _face_detect(self.face_detector, frame_mirrored)
            # 发信号给UI更新画面
            self.update_frame_signal.emit(frame_mirrored, detected_frame, face_area)
            time.sleep(0.03)  # 控制帧率（≈30FPS）

        # 线程退出前释放资源
        self._release_resource()

    def _release_resource(self):
        """释放摄像头资源"""
        if self.cap and self.cap.isOpened():
            self.cap.release()
        self.cap = None

    def stop(self):
        """停止线程"""
        self.running = False
        self.wait()  # 等待线程安全退出
        self._release_resource()


# 3. 业务逻辑主类（对外暴露，整合所有人脸录入功能，继承原始UI）
class FaceRegistrationWindow(QMainWindow, Ui_Registration):
    """
    人脸录入功能主类
    继承原始UI类（Ui_MainWindow），所有逻辑在此实现，不修改原始UI文件
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        # 1. 初始化原始UI（必须调用，绑定UI组件）
        self.setupUi(self)
        # 2. 初始化基础配置（窗口、字体、路径等）
        self._init_basic_config()
        # 3. 初始化核心实例（检测器、识别器、数据库等）
        self._init_core_instances()
        # 4. 初始化线程（摄像头+检测）
        self._init_thread()
        # 5. 绑定UI按钮信号槽（业务逻辑入口）
        self._bind_ui_events()
        # 6. 初始化临时变量（存储拍照后的人脸特征、图像等）
        self._init_temp_vars()

        #保存真实照片和人脸特征
        self.real_face = None
        self.real_face_feature = None
        self.real_picture = None
        self.real_face_area = None

    def _init_basic_config(self):
        """初始化窗口、字体、路径等基础配置"""
        # 窗口配置
        self.setFixedSize(1200, 900)
        self.setWindowFlags(self.windowFlags() & ~Qt.WindowMaximizeButtonHint)  # 禁用最大化
        self.setWindowTitle("人脸录入")

        # # 字体配置
        # self.label.setFont(QFont("SimHei", 20))
        # self.label.setAlignment(Qt.AlignCenter)

        # 路径配置（复用原代码路径）
        self.face_feature_dir = "Face_feature_get"  # 临时人脸特征保存目录
        self.face_db_dir = "face_database"  # 人脸数据库目录
        self.attendance_dir = os.path.join(self.face_db_dir, "attendance")
        # 创建必要目录
        for dir_path in [self.face_feature_dir, self.face_db_dir, self.attendance_dir]:
            if not os.path.exists(dir_path):
                os.makedirs(dir_path)

        # UI组件初始状态
        self.label_camera.setScaledContents(True)  # 图像自适应显示
        self.label_face.setScaledContents(True)
        self.label_photo.setScaledContents(True)
        # self.tableWidget.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.button_close.setEnabled(False)  # 初始关闭按钮禁用（摄像头未开）

        # 提示框配置
        self.msg_box = QMessageBox(self)
        self.msg_box.setWindowTitle("提示")
        self.timer = QTimer()
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self.msg_box.close)

        # 导出标记（复用原代码逻辑）
        self.is_export = False

    def _init_core_instances(self):
        """初始化核心实例（检测器、识别器、数据库等）"""
        # 人脸检测器（MTCNN）
        self.face_detector = MTCNN(r"model_data/mtcnn")
        # 人脸特征编码器（复用原代码的facenet_recognizer）
        self.face_encoder = Face_Encoding()
        # # 人脸数据库操作实例（显示、保存等）
        # self.face_data_show = Face_data_show()
        # # 初始化数据库表格显示
        # self.face_data_show.tablewidget(self.tableWidget)
        # self.face_data_show.tableview(self.tableView_2)
        # self.tableView_2.setEnabled(False)

    def _init_thread(self):
        """初始化内部线程（摄像头检测线程）"""
        self.camera_thread = None  # 摄像头检测线程实例
        self.is_camera_running = False  # 摄像头运行状态标记

    def _bind_ui_events(self):
        """绑定UI按钮与业务逻辑的信号槽"""
        # 摄像头控制按钮
        self.button_open.clicked.connect(self.on_open_camera)  # 打开摄像头
        self.button_close.clicked.connect(self.on_close_camera)  # 关闭摄像头
        # 人脸录入按钮
        self.button_record.clicked.connect(self.on_take_picture)  # 拍照（获取人脸）
        self.button_save.clicked.connect(self.on_save_data)  # 保存人脸数据
        # # 数据库操作按钮
        # self.pushButton_del.clicked.connect(self.on_delete_data)  # 删除人脸数据
        # self.tableWidget.itemClicked.connect(self.on_modify_data)  # 修改人脸数据
        # self.pushButton_excel.clicked.connect(self.on_export_excel)  # 导出Excel
        # # 搜索栏事件
        # self.lineEdit_name.textChanged.connect(self.on_search_face_data)
        # self.comboBox_class.currentIndexChanged.connect(self.on_search_face_data)
        # self.lineEdit_name_2.textChanged.connect(self.on_search_attendance_data)
        # self.comboBox_class_2.currentIndexChanged.connect(self.on_search_attendance_data)
        # # 退出按钮
        # self.pushButton_2.clicked.connect(self.on_exit)

    def _init_temp_vars(self):
        """初始化临时变量（存储拍照后的人脸特征、图像等）"""
        self.temp_face_feature = None  # 拍照后的人脸特征
        self.temp_original_img = None  # 拍照后的原始图像
        self.temp_detected_img = None  # 拍照后的检测图像（带人脸框）
        self.temp_face_area = None  # 拍照后的人脸区域图像

    # ------------------------------ UI事件槽函数 ------------------------------
    def on_open_camera(self):
        """打开摄像头：启动线程，开始人脸检测"""
        if self.is_camera_running:
            self.msg_box.setText("摄像头已在运行中")
            self.msg_box.show()
            self.timer.start(2000)
            return

        # 创建并启动线程（传入检测器实例，避免重复初始化）
        self.camera_thread = _CameraDetectThread(
            camera_index=0,
            face_detector=self.face_detector
        )
        # 绑定线程信号槽
        self.camera_thread.update_frame_signal.connect(self._update_camera_ui)
        self.camera_thread.error_signal.connect(self._show_error_msg)
        # 启动线程
        self.camera_thread.start()
        self.is_camera_running = True
        # 更新UI按钮状态
        self.button_open.setEnabled(False)
        self.button_close.setEnabled(True)
        # self.textEdit.append("✅ 摄像头已打开，等待拍照...")

    def on_close_camera(self):
        """关闭摄像头：停止线程，释放资源"""
        if not self.is_camera_running or not self.camera_thread:
            return

        # 停止线程
        self.camera_thread.stop()
        self.camera_thread = None
        self.is_camera_running = False
        # 更新UI按钮状态
        self.button_open.setEnabled(True)
        self.button_close.setEnabled(False)
        # 清空UI画面
        self.label_camera.clear()
        self.label_face.clear()
        self.label_photo.clear()
        # self.textEdit.append("❌ 摄像头已关闭")
        # 重置临时变量
        self._init_temp_vars()

    def on_take_picture(self):
        """拍照：保存当前帧的人脸图像和特征"""
        # 修复核心错误：明确判断数组是否有效（None或空数组都视为无效）
        if not self.is_camera_running or self.temp_original_img is None or self.temp_original_img.size == 0:
            self.msg_box.setText("请先打开摄像头，确保检测到人脸！")
            self.msg_box.show()
            self.timer.start(2000)
            return
        self.real_face = self.temp_detected_img
        self.real_face_area = self.temp_face_area
        self.real_picture = self.temp_original_img
        # 1. 保存临时图像（复用原代码路径，新增：判断图像是否有效）
        if self.real_picture is not None and self.real_picture.size > 0:
            cv2.imwrite(os.path.join(self.face_feature_dir, "test.jpg"), self.real_picture)
        if self.real_face is not None and self.real_face.size > 0:
            cv2.imwrite(os.path.join(self.face_feature_dir, "face.jpg"), self.real_face)
        if self.real_face_area is not None and self.real_face_area.size > 0:
            cv2.imwrite(os.path.join(self.face_feature_dir, "face_feature.jpg"), self.real_face_area)

        # 2. 提取人脸特征（核心：录入的关键步骤，新增：判断人脸区域是否有效）
        if self.temp_face_area is None or self.temp_face_area.size == 0:
            self._show_error_msg("未检测到有效人脸区域，无法提取特征")
            return

        try:
            self.real_face_feature = self.face_encoder.encode_reface(self.real_face_area)
            if self.real_face_feature is None:
                raise Exception("人脸特征提取失败")
        except Exception as e:
            self._show_error_msg(f"拍照失败：{str(e)}")
            return

        # 3. 更新UI显示（拍照后的图像）
        self._update_photo_ui()
        self.msg_box.setText("拍照成功！请填写信息后点击保存")
        self.msg_box.show()
        self.timer.start(2000)

    def on_save_data(self):
        """保存人脸数据：验证信息→保存到本地数据库→更新表格"""
        # 1. 验证信息是否填写完整
        user_id = self.lineEdit_id.text().strip()  # 标识码
        user_name = self.lineEdit_name.text().strip()  # 姓名
        user_tele = self.lineEdit_3.text().strip()  # 电话号码
        if not (user_id and user_name and user_tele):
            self.msg_box.setText("请填写完整信息（姓名、标识码、电话号码）！")
            self.msg_box.show()
            self.timer.start(2000)
            return

        # 2. 验证是否已拍照（是否有人脸特征）
        if self.real_face_feature is None:
            self.msg_box.setText("请先拍照并确保人脸特征提取成功！")
            self.msg_box.show()
            self.timer.start(2000)
            return

        # 3. 保存到本地数据库（复用原代码local_save逻辑）
        save_result = self._local_save(
            user_id=user_id,
            name=user_name,
            tele=user_tele,
            feature=self.real_face_feature,
            image=self.real_face_area
        )

        # 4. 处理保存结果
        if save_result == 1:
            # 保存成功：更新UI、重置状态
            self.msg_box.setText(f"✅ 人脸录入成功！\n姓名：{user_name}\n标识码：{user_id}")
            # self.face_data_show.tablewidget(self.tableWidget)  # 刷新数据库表格
            # self.textEdit.append(f"✅ 人脸录入成功：{user_name}（{user_id}）")
            # 重置输入框和临时变量
            self._reset_input_and_temp()
        else:
            # 保存失败：显示错误
            self._show_error_msg(f"录入失败：{save_result}")

        self.msg_box.show()
        self.timer.start(3000)

    # ------------------------------ 内部辅助方法 ------------------------------
    def _update_camera_ui(self, original_frame, detected_frame, face_area):
        """更新摄像头UI画面（label_camera）"""
        # 存储当前帧到临时变量（供拍照使用）
        self.temp_original_img = original_frame
        self.temp_detected_img = detected_frame
        self.temp_face_area = face_area

        # 显示检测后的画面（优先），无检测结果则显示原始画面
        show_frame = detected_frame if detected_frame is not None else original_frame
        if show_frame is not None and self.is_camera_running:
            q_img = _cv2_to_qimage(show_frame, scale_to_width=self.label_camera.width(),
                                   scale_to_height=self.label_camera.height())
            self.label_camera.setPixmap(QPixmap.fromImage(q_img))

    def _update_photo_ui(self):
        """更新拍照后的图像UI（label_photo：带框图像，label_face：人脸区域）"""
        # 显示带人脸框的图像（label_photo）
        if self.temp_detected_img is not None:
            photo_qimg = _cv2_to_qimage(self.temp_detected_img,
                                        scale_to_width=self.label_photo.width() - 10,
                                        scale_to_height=self.label_photo.height() - 10)
            self.label_photo.setPixmap(QPixmap.fromImage(photo_qimg))

        # 显示人脸区域图像（label_face）
        if self.temp_face_area is not None:
            face_qimg = _cv2_to_qimage(self.temp_face_area,
                                       scale_to_width=self.label_face.width() - 10,
                                       scale_to_height=self.label_face.height() - 10)
            self.label_face.setPixmap(QPixmap.fromImage(face_qimg))

        self.label_face.setAlignment(Qt.AlignCenter)
        self.label_photo.setAlignment(Qt.AlignCenter)

    def _local_save(self, user_id, name, tele, feature, image):
        """本地保存人脸数据（复用原代码local_save逻辑）"""
        # 检查用户是否已存在
        if user_id in facenet_recognizer.Facenet_recognize().user_ids:
            return "该标识码用户已存在！"

        # 准备保存数据
        save_path = os.path.join(self.face_db_dir, f"{user_id}.bin")
        # 图像缩放（统一尺寸）
        resized_image = cv2.resize(image, (70, 80)) if image is not None else None

        try:
            # 序列化数据并保存
            data = {
                "user_id": user_id,
                "name": name,
                'tele': tele,
                "cls": '用户',
                "feature": pickle.dumps(feature),
                "image": pickle.dumps(resized_image) if resized_image is not None else None
            }
            with open(save_path, "wb") as f:
                pickle.dump(data, f)

            # # 更新识别器数据库和计数
            # facenet_recognizer.Facenet_recognize().local_database_update()
            # facenet_recognizer.Facenet_recognize().face_recognition_counts[name] = 0
            # # 刷新考勤表格
            # self.face_data_show.tableview(self.face_data_show.table)
            return 1  # 保存成功标记
        except Exception as e:
            return f"保存失败：{str(e)}"


    def _reset_input_and_temp(self):
        """重置输入框和临时变量"""
        # 重置输入框
        self.lineEdit_id.clear()
        self.lineEdit_3.clear()
        self.lineEdit_name.clear()
        # 重置临时变量
        self._init_temp_vars()
        # 重置图像显示（可选：保留历史记录则注释）
        self.label_face.clear()
        self.label_photo.clear()

    def _show_error_msg(self, msg):
        """显示错误提示"""
        self.msg_box.setIcon(QMessageBox.Warning)
        self.msg_box.setText(f"❌ {msg}")
        self.msg_box.show()
        self.timer.start(3000)
        # self.textEdit.append(f"❌ 错误：{msg}")

    # ------------------------------ 窗口生命周期管理 ------------------------------
    def closeEvent(self, event):
        """窗口关闭时：先关闭摄像头，再停止线程、释放资源并退出"""
        app = QApplication.instance()

        # 关键步骤：如果摄像头正在运行，先执行关闭摄像头操作
        if self.is_camera_running:
            self.on_close_camera()  # 执行摄像头关闭逻辑（断连、释放等）

        # 停止摄像头线程（确保线程资源释放）
        if self.camera_thread and self.camera_thread.isRunning():
            self.camera_thread.stop()  # 假设stop()方法会安全终止线程
            self.camera_thread.wait(1000)  # 等待1秒确保线程完全停止
        # 允许窗口关闭并退出应用
        event.accept()  # 接受关闭事件
        # if app:
        #     app.quit()  # 退出应用


# 测试入口（单独运行人脸录入功能）
if __name__ == '__main__':
    import sys
    from PyQt5.QtWidgets import QApplication

    app = QApplication(sys.argv)
    # 确保中文显示正常
    app.setFont(QFont("SimHei"))
    # 启动人脸录入窗口
    window = FaceRegistrationWindow()
    window.show()
    sys.exit(app.exec_())
