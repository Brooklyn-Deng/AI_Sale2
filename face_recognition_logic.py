from PyQt5.QtCore import QThread, pyqtSignal, Qt
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import QMainWindow
import cv2
import numpy as np
from face_recognition_engine import FaceRecognizer  # 你的人脸识别主类
from ui_py.face_Recognition import Ui_Recognition  # 原始UI类（完全不修改）
from PIL import Image, ImageDraw, ImageFont  # 用于中文显示


# 1. 中文绘制工具函数（内部封装，不侵入UI）
def _cv2_add_chinese_text(img, text, position, text_color=(0, 255, 0), text_size=20):
    """OpenCV图像绘制中文（内部使用，不对外暴露）"""
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(img_rgb)
    # 中文字体路径（确保存在，可根据系统调整）
    font_path = r"model_data/simhei.ttf"
    try:
        font = ImageFont.truetype(font_path, text_size, encoding="utf-8")
    except:
        font = ImageFont.load_default()
        print(f"警告：中文字体加载失败，使用默认字体")

    draw = ImageDraw.Draw(pil_img)
    draw.text(position, text, font=font, fill=text_color)
    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)


# 2. 人脸识别工作线程（耗时操作放子线程，避免UI卡顿）
class _FaceRecogThread(QThread):
    """内部线程类，不对外暴露"""
    update_signal = pyqtSignal(np.ndarray, str)  # 传递：处理后画面 + 识别信息
    recognize_success = pyqtSignal(dict)  # 新增：识别成功信号（传递用户信息：name、user_id）

    def __init__(self, camera_index=0):
        super().__init__()
        self.camera_index = camera_index
        self.running = False
        self.recognizer = None  # 人脸识别实例
        # 新增：已签到用户集合（记忆已成功签到的用户，避免重复）
        self.recognized_users = set()
        # 新增：连续无脸帧计数器（判断人脸是否离开）
        self.no_face_frames = 0
        # 新增：无脸阈值（连续30帧≈1秒无脸后，重置已签到状态）
        self.no_face_threshold = 30
        # 新增：连续识别计数（改为实例变量，跨帧维护状态，避免局部变量重置）
        self.continuous_count = {}

    def run(self):
        self.running = True
        # 初始化人脸识别器
        try:
            self.recognizer = FaceRecognizer()
            # 初始化连续识别计数（为数据库中每个已知用户创建独立计数）
            self.continuous_count = {name: 0 for name in self.recognizer.face_db.names}
        except Exception as e:
            self.update_signal.emit(np.zeros((480, 640, 3), dtype=np.uint8), f"初始化失败：{str(e)}")
            return

        # 打开摄像头（低延迟配置）
        cap = cv2.VideoCapture(self.camera_index)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # 减少缓冲，降低延迟
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        if not cap.isOpened():
            self.update_signal.emit(np.zeros((480, 640, 3), dtype=np.uint8), "无法打开摄像头，请检查设备")
            return

        required_count = 20  # 连续3次识别成功才确认签到（兼顾可靠性和体验）

        while self.running:
            ret, frame = cap.read()
            if not ret:
                self.update_signal.emit(np.zeros((480, 640, 3), dtype=np.uint8), "摄像头读取失败")
                break

            frame = cv2.flip(frame, 1)  # 镜像翻转（更自然）
            result_frame = frame.copy()
            info_text = "等待检测人脸..."

            # 检测人脸
            boxes, faces = self.recognizer.detect_faces(frame, scale_factor=0.5)
            if boxes is not None and len(boxes) > 0:
                # 检测到人脸：重置无脸帧计数器（避免误判人脸离开）
                self.no_face_frames = 0
                # 提取人脸特征
                features = [self.recognizer.face_encoder.encode_reface(face) for face in faces]
                features = [f for f in features if f is not None]

                if features:
                    for i, (box, feat) in enumerate(zip(boxes, features)):
                        xmin, ymin, xmax, ymax = map(int, box[:4])
                        # 计算与数据库特征的距离
                        distances = self.recognizer.face_distance(self.recognizer.face_db.face_encodings, feat)
                        min_dist = np.min(distances)
                        best_idx = np.argmin(distances)

                        # 判断识别结果
                        if min_dist <= 0.8 and best_idx < len(self.recognizer.face_db.names):
                            name = self.recognizer.face_db.names[best_idx]
                            user_id = self.recognizer.face_db.user_ids[best_idx]
                            cls = self.recognizer.face_db.classes[best_idx]

                            # 核心逻辑1：先判断是否已签到
                            if name in self.recognized_users:
                                # 已签到用户：直接显示“已签到”，不重复计数/签到
                                info_text = f"✅ 已识别：{name}（标识码：{user_id}）"
                                color = (0, 255, 0)  # 绿色
                            else:
                                # 未签到用户：继续累计识别次数
                                self.continuous_count[name] += 1
                                if self.continuous_count[name] >= required_count:
                                    # 连续识别成功：更新考勤+标记为已签到
                                    self.recognizer.face_db.update_attendance(user_id=user_id)
                                    self.recognized_users.add(name)  # 加入已签到集合
                                    self.continuous_count[name] = 0  # 重置该用户计数
                                    info_text = f"✅ 识别成功：{name}（个人标识码：{user_id}）"
                                    color = (0, 255, 0)  # 绿色
                                    # 发射「识别成功」信号，传递用户信息
                                    self.recognize_success.emit({"name": name, "user_id": user_id, "cls": cls})
                                else:
                                    # 识别中：显示当前计数进度
                                    info_text = f"🔍 识别中：{name}（{self.continuous_count[name]}/{required_count}）"
                                    color = (0, 255, 255)  # 黄色

                            # 绘制人脸框+中文姓名（已签到/识别中用对应颜色）
                            cv2.rectangle(result_frame, (xmin, ymin), (xmax, ymax), color, 2)
                            result_frame = _cv2_add_chinese_text(
                                result_frame, name, (xmin, ymin - 30), color, 20
                            )
                        else:
                            # 未知人脸：不影响已签到状态，仅重置已知用户的计数
                            name = "Unknown"
                            info_text = "❌ 未识别到已知人脸"
                            for known_name in self.recognizer.face_db.names:
                                self.continuous_count[known_name] = 0  # 重置已知用户计数
                            # 绘制未知人脸框+文字
                            cv2.rectangle(result_frame, (xmin, ymin), (xmax, ymax), (0, 0, 255), 2)
                            result_frame = _cv2_add_chinese_text(
                                result_frame, "Unknown", (xmin, ymin - 30), (0, 0, 255), 20
                            )
                else:
                    info_text = "⚠️ 人脸特征提取失败"
                    # 特征提取失败：重置所有已知用户的计数
                    for known_name in self.recognizer.face_db.names:
                        self.continuous_count[known_name] = 0
            else:
                # 未检测到人脸：累计无脸帧计数
                self.no_face_frames += 1
                info_text = "❓ 未检测到人脸"

                # 核心逻辑2：连续无脸超过阈值，重置已签到状态
                if self.no_face_frames >= self.no_face_threshold:
                    self.recognized_users.clear()  # 清空已签到记录
                    self.continuous_count = {name: 0 for name in self.recognizer.face_db.names}  # 重置所有计数
                    info_text += "（已重置签到状态）"  # 提示用户状态已重置

            # 发送信号，通知UI更新画面和信息
            self.update_signal.emit(result_frame, info_text)

        cap.release()  # 释放摄像头
        self.running = False

    def stop(self):
        self.running = False
        self.wait()  # 等待线程安全退出


# 3. 业务逻辑主类（继承UI窗口，整合所有功能）
class FaceRecognitionWindow(QMainWindow, Ui_Recognition):
    """
    继承原始UI类（Ui_Recognition），所有逻辑在这里实现
    完全不修改原始face_Recognition.py
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        # 1. 调用原始UI的初始化（等同于ui.setupUi(self)，但通过继承自动关联）
        self.setupUi(self)

        # 2. 初始化人脸识别线程（核心逻辑）
        self._init_face_thread()
        self.last_info_text = ""


    def _init_face_thread(self):
        """初始化线程+绑定信号槽（所有逻辑内部封装）"""
        self.face_thread = _FaceRecogThread(camera_index=0)
        # 绑定线程信号到UI更新函数（线程结果→UI显示）
        self.face_thread.update_signal.connect(self._update_ui)
        # 启动线程
        self.face_thread.start()

    def _update_ui(self, frame, info):
        """更新UI：显示摄像头画面+识别信息（访问UI组件，不修改UI定义）"""
        # 1. 显示摄像头画面（用UI中的label_rec组件，与原始UI保持一致）
        h, w, c = frame.shape
        # OpenCV(BGR) → QImage(RGB)（PyQt仅支持RGB格式图像）
        q_img = QImage(frame.data, w, h, w * c, QImage.Format_BGR888)
        # 缩放图像以适配label大小（保持宽高比，避免拉伸变形）
        pixmap = QPixmap.fromImage(q_img).scaled(
            self.label_rec.size(),
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation
        )
        self.label_rec.setPixmap(pixmap)  # 赋值给UI的画面显示组件
        if info != self.last_info_text:
            # 2. 显示识别信息（用UI中的textEdit组件，与原始UI保持一致）
            self.textEdit.append(info)  # 追加最新识别信息
            # 自动滚动到最底部，方便查看最新结果
            self.textEdit.verticalScrollBar().setValue(
                self.textEdit.verticalScrollBar().maximum()
            )
            # 更新「上一次信息」的记录
            self.last_info_text = info

    def closeEvent(self, event):
        """窗口关闭时：停止线程+释放资源（避免内存泄漏/摄像头占用）"""
        if hasattr(self, "face_thread") and self.face_thread.isRunning():
            self.face_thread.stop()
        event.accept()