import os
import pickle
import time

import cv2
import numpy as np
import torch
from PIL import ImageFont, ImageDraw, Image
from torch import nn
from torchvision import transforms
from nets.facenet import Facenet
from detection.face_detect import MTCNN
import datetime


class Face_Encoding:
    def __init__(self, encoding=0):
        self.input_shape = [160, 160, 3]
        self.facenet_backbone = "mobilenet"
        self.device = self._resolve_device()
        self.cuda = self.device.type == "cuda"
        self.facenet_model_path = "model_data/facenet_mobilenet.pth"
        # self.path = r"face_database\faces"
        self.generate()

    @staticmethod
    def _resolve_device():
        # Default to CPU for stability. Set AI_SALE_USE_CUDA=1 to opt in CUDA.
        prefer_cuda = os.getenv("AI_SALE_USE_CUDA", "0").strip().lower() in {"1", "true", "yes", "on"}
        if prefer_cuda and torch.cuda.is_available():
            try:
                # Run a real CUDA op test instead of only allocation.
                x = torch.randn((1, 1, 8, 8), device="cuda")
                w = torch.randn((1, 1, 3, 3), device="cuda")
                _ = torch.nn.functional.conv2d(x, w)
                return torch.device("cuda")
            except Exception:
                pass
        return torch.device("cpu")

    def generate(self):
        # 载入模型与权值
        self.facenet = Facenet(backbone=self.facenet_backbone, mode="predict").eval()
        device = self.device

        state_dict = torch.load(self.facenet_model_path, map_location=device)
        self.facenet.load_state_dict(state_dict, strict=False)
        # 加速训练
        if self.cuda:
            self.facenet = nn.DataParallel(self.facenet)
        self.facenet = self.facenet.to(self.device)
        print('模型加载完成！')
    def img_generate(self, image, size):
        """
        Resize and pad the input image to the target size.

        Args:
            image: Input image (NumPy array, shape: [height, width, 3])
            size: Target size (width, height)

        Returns:
            new_image: Processed image (NumPy array, shape: [size[1], size[0], 3])
        """
        # 检查输入图像是否有效
        if image is None or image.size == 0:
            print("错误：输入图像为空")
            return None

        ih, iw, _ = image.shape if len(image.shape) == 3 else (0, 0, 0)
        if ih == 0 or iw == 0:
            print(f"错误：输入图像尺寸无效，shape={image.shape}")
            return None

        w, h = size
        # 计算缩放到目标尺寸的比例
        scale = min(w / iw, h / ih)
        nw = int(iw * scale)
        nh = int(ih * scale)

        # 调整图像大小
        try:
            image = cv2.resize(image, (nw, nh))
            # 创建目标尺寸的空白图像，填充为 128
            new_image = np.ones([size[1], size[0], 3], dtype=np.float32) * 128
            # 将调整后的图像放置到中心
            new_image[(h - nh) // 2:nh + (h - nh) // 2, (w - nw) // 2:nw + (w - nw) // 2] = image
            return new_image
        except Exception as e:
            print(f"图像处理失败：{str(e)}")
            return None

    def encode_reface(self, img):
        """
        Encode a face image to a feature vector.

        Args:
            img: Input face image (NumPy array)

        Returns:
            face_encoding: Feature vector (NumPy array) or None if encoding fails
        """
        with torch.no_grad():
            crop_img = self.img_generate(img, (self.input_shape[0], self.input_shape[1]))
            if crop_img is None:
                print("人脸编码失败：图像预处理失败")
                return None

            crop_img = torch.from_numpy(
                np.expand_dims(np.transpose(np.array(crop_img, np.float32) / 255, (2, 0, 1)), 0))
            crop_img = crop_img.to(self.device)
            try:
                face_encoding = self.facenet(crop_img)[0].cpu().numpy()
                return face_encoding
            except Exception as e:
                print(f"人脸编码失败：{str(e)}")
                return None


class FaceDatabase:
    """人脸数据库管理类，负责加载、更新和维护人脸数据"""

    def __init__(self, database_path="face_database"):
        self.database_path = database_path
        self.attendance_dir = os.path.join(database_path, "attendance")
        self.attendance_file = os.path.join(self.attendance_dir, "attendance.bin")
        self.faces_dir = os.path.join(database_path, "faces")

        # 初始化数据存储
        self.user_ids = []
        self.names = []
        self.classes = []
        self.face_encodings = []
        self.face_images = []

        # 确保必要的目录存在
        self._ensure_directories()

        # 加载数据库
        self.load_database()

    def _ensure_directories(self):
        """确保数据库所需的目录存在"""
        for dir_path in [self.database_path, self.attendance_dir, self.faces_dir]:
            if not os.path.exists(dir_path):
                os.makedirs(dir_path)
                print(f"创建目录: {dir_path}")

    def load_database(self):
        """从本地文件加载人脸数据库"""
        try:
            # 清空现有数据
            self.user_ids = []
            self.names = []
            self.classes = []
            self.face_encodings = []
            self.face_images = []

            # 遍历数据库目录中的所有.bin文件
            for filename in os.listdir(self.database_path):
                if filename.endswith(".bin") and not filename.startswith("."):
                    file_path = os.path.join(self.database_path, filename)

                    try:
                        with open(file_path, "rb") as f:
                            data = pickle.load(f)

                        # 提取数据
                        self.user_ids.append(data["user_id"])
                        self.names.append(data["name"])
                        self.classes.append(data["cls"])
                        self.face_encodings.append(data["feature"])
                        self.face_images.append(data["image"])

                    except Exception as e:
                        print(f"加载文件 {filename} 失败: {str(e)}")

            # 转换为numpy数组以便处理
            self.face_encodings = np.array(self.face_encodings)
            self.face_images = np.array(self.face_images)

            # 同步考勤数据
            self.sync_attendance_data()

            print(f"人脸数据库加载完成，共 {len(self.user_ids)} 条记录")
            return True

        except Exception as e:
            print(f"加载人脸数据库失败: {str(e)}")
            return False

    def sync_attendance_data(self):
        """同步考勤数据与当前人脸数据库"""
        # 加载现有考勤数据
        if os.path.exists(self.attendance_file):
            try:
                with open(self.attendance_file, "rb") as f:
                    records = pickle.load(f)
            except Exception as e:
                print(f"加载考勤文件失败: {str(e)}")
                records = []
        else:
            records = []

        # 创建当前用户字典
        current_users = {uid: {"name": name, "cls": cls}
                         for uid, name, cls in zip(self.user_ids, self.names, self.classes)}

        # 更新考勤记录
        new_records = []
        for uid in self.user_ids:
            # 查找现有记录
            existing_record = next((r for r in records if r["user_id"] == uid), None)
            if existing_record:
                # 更新姓名和班级
                existing_record["name"] = current_users[uid]["name"]
                existing_record["cls"] = current_users[uid]["cls"]
                new_records.append(existing_record)
            else:
                # 新用户，初始化未签到
                new_records.append({
                    "user_id": uid,
                    "name": current_users[uid]["name"],
                    "cls": current_users[uid]["cls"],
                    "is_arrived": "未签到",
                    "arrival_time": ""
                })

        # 保存更新后的考勤数据
        self.update_attendance(new_records)
        print("考勤数据同步完成")

    def update_attendance(self, attendance_data=None, user_id=None, is_arrived=True):
        """
        更新考勤数据

        Args:
            attendance_data: 完整的考勤数据列表，如果提供则直接替换
            user_id: 要更新的用户ID
            is_arrived: 是否签到
        """
        if attendance_data is not None:
            records = attendance_data
        else:
            # 加载现有数据
            if os.path.exists(self.attendance_file):
                try:
                    with open(self.attendance_file, "rb") as f:
                        records = pickle.load(f)
                except Exception as e:
                    print(f"加载考勤文件失败: {str(e)}")
                    records = []
            else:
                records = []

            # 更新指定用户的签到状态
            if user_id:
                current_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                for record in records:
                    if record["user_id"] == user_id:
                        record["is_arrived"] = "是" if is_arrived else "未签到"
                        if is_arrived:
                            record["arrival_time"] = current_time
                        break

        # 保存考勤数据
        try:
            with open(self.attendance_file, "wb") as f:
                pickle.dump(records, f)
            print(f"考勤数据已更新: {self.attendance_file}")
            return True
        except Exception as e:
            print(f"保存考勤数据失败: {str(e)}")
            return False

    def add_face(self, user_id, name, cls, feature, image):
        """
        向数据库添加新的人脸信息

        Args:
            user_id: 用户ID(学号)
            name: 姓名
            cls: 班级
            feature: 人脸特征向量
            image: 人脸图像

        Returns:
            bool: 添加成功返回True，否则返回False
        """
        if user_id in self.user_ids:
            print(f"错误: 用户ID {user_id} 已存在")
            return False

        try:
            # 保存人脸数据
            file_path = os.path.join(self.database_path, f"{user_id}.bin")
            data = {
                "user_id": user_id,
                "name": name,
                "cls": cls,
                "feature": feature,
                "image": image
            }

            with open(file_path, "wb") as f:
                pickle.dump(data, f)

            # 保存人脸图片
            img_path = os.path.join(self.faces_dir, f"{user_id}.jpg")
            cv2.imwrite(img_path, image)

            # 重新加载数据库
            self.load_database()
            print(f"成功添加新用户: {name} (ID: {user_id})")
            return True

        except Exception as e:
            print(f"添加用户失败: {str(e)}")
            return False

    def delete_face(self, user_id):
        """
        从数据库删除人脸信息

        Args:
            user_id: 要删除的用户ID

        Returns:
            bool: 删除成功返回True，否则返回False
        """
        if user_id not in self.user_ids:
            print(f"错误: 用户ID {user_id} 不存在")
            return False

        try:
            # 删除人脸数据文件
            file_path = os.path.join(self.database_path, f"{user_id}.bin")
            if os.path.exists(file_path):
                os.remove(file_path)

            # 删除人脸图片
            img_path = os.path.join(self.faces_dir, f"{user_id}.jpg")
            if os.path.exists(img_path):
                os.remove(img_path)

            # 更新考勤数据
            if os.path.exists(self.attendance_file):
                with open(self.attendance_file, "rb") as f:
                    records = pickle.load(f)

                # 过滤掉要删除的用户
                records = [r for r in records if r["user_id"] != user_id]

                with open(self.attendance_file, "wb") as f:
                    pickle.dump(records, f)

            # 重新加载数据库
            self.load_database()
            print(f"成功删除用户: {user_id}")
            return True

        except Exception as e:
            print(f"删除用户失败: {str(e)}")
            return False

    def modify_face(self, old_user_id, new_user_id=None, new_name=None, new_cls=None):
        """
        修改人脸信息

        Args:
            old_user_id: 原用户ID
            new_user_id: 新用户ID(可选)
            new_name: 新姓名(可选)
            new_cls: 新班级(可选)

        Returns:
            bool: 修改成功返回True，否则返回False
        """
        if old_user_id not in self.user_ids:
            print(f"错误: 用户ID {old_user_id} 不存在")
            return False

        try:
            # 找到用户索引
            index = self.user_ids.index(old_user_id)
            file_path = os.path.join(self.database_path, f"{old_user_id}.bin")

            # 加载现有数据
            with open(file_path, "rb") as f:
                data = pickle.load(f)

            # 更新数据
            if new_user_id and new_user_id != old_user_id:
                if new_user_id in self.user_ids:
                    print(f"错误: 新用户ID {new_user_id} 已存在")
                    return False
                data["user_id"] = new_user_id

            if new_name:
                data["name"] = new_name

            if new_cls:
                data["cls"] = new_cls

            # 保存更新后的数据
            if new_user_id and new_user_id != old_user_id:
                # 如果用户ID改变，删除旧文件
                os.remove(file_path)
                file_path = os.path.join(self.database_path, f"{new_user_id}.bin")

            with open(file_path, "wb") as f:
                pickle.dump(data, f)

            # 重新加载数据库
            self.load_database()
            print(f"成功修改用户信息: {old_user_id}")
            return True

        except Exception as e:
            print(f"修改用户信息失败: {str(e)}")
            return False


class FaceRecognizer:
    """人脸识别主类，整合检测、编码和识别功能"""

    def __init__(self, database_path="face_database", mtcnn_model_path="model_data/mtcnn"):
        # 初始化组件
        self.face_detector = MTCNN(mtcnn_model_path)
        self.face_encoder = Face_Encoding()
        self.face_db = FaceDatabase(database_path)

        # 识别参数
        self.tolerance = 0.8  # 人脸识别阈值
        self.recognition_count = 3  # 连续识别成功次数
        self.face_recognition_counts = {name: 0 for name in self.face_db.names}

        print("人脸识别模块初始化完成")

    def detect_faces(self, image, scale_factor=1.0):
        """
        检测图像中的人脸

        Args:
            image: 输入图像
            scale_factor: 缩放因子，用于加速检测

        Returns:
            boxes: 人脸框坐标数组，形状为[N, 4]，格式为[xmin, ymin, xmax, ymax]
            faces: 裁剪出的人脸图像列表
        """
        if image is None:
            print("错误: 输入图像为空")
            return None, []

        # 可选：缩小图像以加速检测
        if scale_factor != 1.0:
            h, w = image.shape[:2]
            small_image = cv2.resize(image, (int(w * scale_factor), int(h * scale_factor)))
            boxes = self.face_detector.infer_image(small_image)

            # 映射回原始尺寸
            if boxes is not None and len(boxes) > 0:
                boxes[:, [0, 2]] /= scale_factor
                boxes[:, [1, 3]] /= scale_factor
        else:
            boxes = self.face_detector.infer_image(image)

        if boxes is None or len(boxes) == 0:
            return None, []

        # 裁剪人脸
        faces = []
        h, w = image.shape[:2]

        for box in boxes:
            xmin, ymin, xmax, ymax = box[:4].astype(int)
            # 确保坐标在有效范围内
            xmin = max(0, xmin)
            ymin = max(0, ymin)
            xmax = min(w, xmax)
            ymax = min(h, ymax)

            # 裁剪人脸区域
            face = image[ymin:ymax, xmin:xmax]
            if face.size > 0:
                faces.append(face)

        return boxes, faces

    def recognize_faces(self, image):
        """
        识别图像中的人脸

        Args:
            image: 输入图像

        Returns:
            result_image: 绘制了人脸框和识别结果的图像
            recognized_names: 识别出的姓名列表
            boxes: 人脸框坐标数组
        """
        if image is None:
            print("错误: 输入图像为空")
            return None, [], None

        # 复制原始图像用于绘制结果
        result_image = image.copy()

        # 检测人脸
        boxes, faces = self.detect_faces(image, scale_factor=0.5)
        if boxes is None or len(faces) == 0:
            return result_image, [], None

        # 提取人脸特征
        face_features = []
        for face in faces:
            feature = self.face_encoder.encode_face(face)
            if feature is not None:
                face_features.append(feature)

        # 识别人脸
        recognized_names = []
        if face_features and len(self.face_db.face_encodings) > 0:
            for feature in face_features:
                # 计算与数据库中所有人脸的距离
                distances = self.face_distance(self.face_db.face_encodings, feature)
                min_distance = np.min(distances)
                best_match_index = np.argmin(distances)

                # 判断是否匹配成功
                if min_distance <= self.tolerance:
                    name = self.face_db.names[best_match_index]
                    # 更新识别计数
                    if name in self.face_recognition_counts:
                        self.face_recognition_counts[name] += 1
                        # 如果达到连续识别次数，更新考勤
                        if self.face_recognition_counts[name] >= self.recognition_count:
                            user_id = self.face_db.user_ids[best_match_index]
                            self.face_db.update_attendance(user_id=user_id)
                            # 重置计数，避免重复签到
                            self.face_recognition_counts[name] = 0
                else:
                    name = "Unknown"

                recognized_names.append(name)
        else:
            recognized_names = ["Unknown"] * len(faces)

        # 绘制识别结果
        self._draw_recognition_results(result_image, boxes, recognized_names)

        return result_image, recognized_names, boxes

    import pickle  # 确保导入pickle模块

    def face_distance(self, face_encodings, face_to_compare):
        """处理二进制序列化特征，恢复为numpy数组"""
        if len(face_encodings) == 0:
            return np.empty((0))

        processed_encodings = []
        for enc in face_encodings:
            # 1. 处理二进制序列化数据（最常见情况）
            if isinstance(enc, bytes):
                try:
                    # 反序列化二进制数据为numpy数组
                    enc_array = pickle.loads(enc)
                    processed_encodings.append(enc_array.astype(np.float32))
                    continue
                except:
                    pass  # 反序列化失败则尝试其他方式

            # 2. 处理字符串格式（之前的情况）
            if isinstance(enc, str):
                # 尝试判断是否是二进制字符串的字符串表示（如"b'xxx'"）
                if enc.startswith("b'") and enc.endswith("'"):
                    try:
                        # 提取二进制内容并反序列化
                        byte_data = eval(enc)  # 转换为bytes类型
                        enc_array = pickle.loads(byte_data)
                        processed_encodings.append(enc_array.astype(np.float32))
                        continue
                    except:
                        pass

                # 普通字符串数组格式（如"[0.1, 0.2, ...]"）
                try:
                    enc_str = enc.strip('[]').replace(' ', '')
                    enc_list = list(map(float, enc_str.split(',')))
                    processed_encodings.append(np.array(enc_list, dtype=np.float32))
                    continue
                except:
                    pass

            # 3. 处理正常的numpy数组
            if isinstance(enc, np.ndarray):
                processed_encodings.append(enc.astype(np.float32))
                continue

            # 如果所有转换都失败，抛出明确错误
            raise ValueError(f"无法解析特征数据：{type(enc)}，请清理数据库重新添加")

        # 处理待比较特征
        face_to_compare = np.array(face_to_compare, dtype=np.float32)

        # 计算距离
        return np.linalg.norm(np.array(processed_encodings) - face_to_compare, axis=1)

    def cosine_similarity(self, vec1, vec2):
        """计算两个向量的余弦相似度"""
        dot_product = np.dot(vec1, vec2)
        norm_vec1 = np.linalg.norm(vec1)
        norm_vec2 = np.linalg.norm(vec2)
        if norm_vec1 == 0 or norm_vec2 == 0:
            return 0.0
        return dot_product / (norm_vec1 * norm_vec2)

    def _draw_recognition_results(self, image, boxes, names):
        """在图像上绘制人脸框和识别结果"""
        red = (0, 0, 255)
        green = (0, 255, 0)
        yellow = (0, 255, 255)

        for i, (box, name) in enumerate(zip(boxes, names)):
            xmin, ymin, xmax, ymax = box[:4].astype(int)

            # 确定人脸框颜色
            if name == "Unknown":
                color = red
            else:
                # 检查是否已签到
                user_index = self.face_db.names.index(name) if name in self.face_db.names else -1
                if user_index != -1:
                    user_id = self.face_db.user_ids[user_index]
                    # 检查考勤状态
                    if os.path.exists(self.face_db.attendance_file):
                        with open(self.face_db.attendance_file, "rb") as f:
                            records = pickle.load(f)
                        record = next((r for r in records if r["user_id"] == user_id), None)
                        if record and record["is_arrived"] == "是":
                            color = green
                        else:
                            color = yellow
                    else:
                        color = yellow
                else:
                    color = red

            # 绘制人脸框
            cv2.rectangle(image, (xmin, ymin), (xmax, ymax), color, 2)

            # 绘制姓名标签
            label = f"{name}"
            cv2.putText(image, label, (xmin, ymin - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

    def reset_recognition_counts(self):
        """重置人脸识别计数器"""
        self.face_recognition_counts = {name: 0 for name in self.face_db.names}
        print("人脸识别计数器已重置")

    def get_attendance_data(self):
        """获取考勤数据"""
        if os.path.exists(self.face_db.attendance_file):
            try:
                with open(self.face_db.attendance_file, "rb") as f:
                    return pickle.load(f)
            except Exception as e:
                print(f"获取考勤数据失败: {str(e)}")
                return []
        return []

    def export_attendance(self, export_path=None):
        """导出考勤数据到Excel"""
        try:
            import pandas as pd

            attendance_data = self.get_attendance_data()
            if not attendance_data:
                print("没有考勤数据可导出")
                return False

            # 创建DataFrame
            df = pd.DataFrame(attendance_data)
            df = df[["user_id", "name", "cls", "is_arrived", "arrival_time"]]
            df.columns = ["学号", "姓名", "班级", "是否签到", "签到时间"]

            # 确定导出路径
            if not export_path:
                today = datetime.datetime.now().strftime("%Y%m%d")
                export_path = os.path.join(self.face_db.attendance_dir, f"{today}_attendance.xlsx")

            # 导出到Excel
            df.to_excel(export_path, index=False)
            print(f"考勤数据已导出到: {export_path}")
            return True

        except Exception as e:
            print(f"导出考勤数据失败: {str(e)}")
            return False


def cv2_add_chinese_text(img, text, position, text_color=(0, 255, 0), text_size=20):
    """
    在OpenCV图像上绘制中文
    :param img: OpenCV图像（BGR格式）
    :param text: 要绘制的中文文本
    :param position: 绘制位置 (x, y)
    :param text_color: 文本颜色（BGR格式，默认绿色）
    :param text_size: 文本大小
    :return: 绘制后的OpenCV图像
    """
    # 1. 将OpenCV的BGR图像转为PIL的RGB图像
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(img_rgb)

    # 2. 加载中文字体（必须指定支持中文的字体文件路径）
    # 注意：需要替换为你的电脑上真实存在的中文字体路径
    # Windows系统默认字体路径示例：C:/Windows/Fonts/simhei.ttf（黑体）
    # Mac系统示例：/System/Library/Fonts/PingFang.ttc（苹方）
    font_path = r"model_data/simhei.ttf"  # 替换为你的字体路径
    try:
        font = ImageFont.truetype(font_path, text_size, encoding="utf-8")
    except:
        # 如果字体加载失败，使用默认字体（可能仍无法显示中文）
        font = ImageFont.load_default()
        print(f"警告：无法加载中文字体，请检查路径是否正确：{font_path}")

    # 3. 在PIL图像上绘制中文
    draw = ImageDraw.Draw(pil_img)
    draw.text(position, text, font=font, fill=text_color)

    # 4. 将PIL图像转回OpenCV的BGR格式
    img_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    return img_bgr


def real_time_face_recognition(
    camera_index=0,          # 摄像头索引（0=默认，1=外接）
    mtcnn_model_path="model_data/mtcnn",
    database_path="face_database",
    tolerance=0.8,           # 识别阈值（0.7-0.9）
    required_recognitions=3  # 连续识别N次成功触发签到
):
    # ---------------------- 1. 初始化核心模块 ----------------------
    try:
        recognizer = FaceRecognizer(
            mtcnn_model_path=mtcnn_model_path,
            database_path=database_path
        )
        recognizer.tolerance = tolerance  # 设置识别严格度
        print("✅ 实时识别模块就绪！")
        print(f"📷 摄像头索引：{camera_index} | 按 'q' 退出")
        print(f"📋 数据库人数：{len(recognizer.face_db.user_ids)} 人（{recognizer.face_db.names}）")
    except Exception as e:
        print(f"❌ 初始化失败：{str(e)}")
        return

    # ---------------------- 2. 初始化摄像头（低延迟配置） ----------------------
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print(f"❌ 无法打开摄像头（索引：{camera_index}），请尝试修改为1")
        return

    # 关键优化：设置低延迟参数（减少摄像头缓冲）
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # 缓冲帧数量设为1（默认3，缓冲多会导致延迟）
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)  # 分辨率：640x480（平衡速度和清晰度）
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)  # 目标帧率：30（流畅实时的最低要求）

    # ---------------------- 3. 实时识别核心逻辑（低延迟处理） ----------------------
    # 用于记录每个人的连续识别次数（避免单次误识别）
    continuous_recognitions = {name: 0 for name in recognizer.face_db.names}
    last_frame_time = 0  # 记录上一帧处理时间（避免重复处理）
    frame_interval = 1   # 每1帧处理一次（可改为2减少负载，不影响实时性）
    frame_count = 0

    while True:
        # 3.1 控制帧处理频率（避免CPU过载）
        current_time = time.time()
        if current_time - last_frame_time < 1/30:  # 确保不超过30帧/秒
            continue
        last_frame_time = current_time

        # 3.2 读取摄像头帧（跳过缓冲帧，降低延迟）
        ret, frame = cap.read()
        if not ret:
            print("❌ 摄像头读取失败，可能已断开")
            break
        frame = cv2.flip(frame, 1)  # 镜像翻转（更自然）
        result_frame = frame.copy()  # 用于绘制结果

        # 3.3 间隔处理帧（减少计算量，保持实时）
        frame_count += 1
        if frame_count % frame_interval != 0:
            # 不处理时直接显示原帧（避免画面卡顿）
            cv2.imshow("Real-Time Face Recognition (Press 'q' to Exit)", result_frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            continue

        # ---------------------- 4. 核心：实时检测+识别 ----------------------
        # 快速检测人脸（缩小画面到480p，检测速度提升2倍）
        h, w = frame.shape[:2]
        small_frame = cv2.resize(frame, (480, int(h*(480/w))))  # 缩小画面
        boxes, faces = recognizer.detect_faces(small_frame, scale_factor=1.0)

        # 5. 处理识别结果（实时更新状态）
        if boxes is not None and len(boxes) > 0:
            # 还原人脸框到原尺寸
            scale = w / 480  # 缩放比例
            boxes = boxes * scale  # 人脸框坐标还原

            # 提取人脸特征并识别
            face_features = [recognizer.face_encoder.encode_reface(face) for face in faces]
            face_features = [f for f in face_features if f is not None]  # 过滤无效特征

            if face_features:
                # 逐个识别人脸
                for i, (box, feature) in enumerate(zip(boxes, face_features)):
                    xmin, ymin, xmax, ymax = map(int, box[:4])
                    # 计算与数据库人脸的距离
                    distances = recognizer.face_distance(recognizer.face_db.face_encodings, feature)
                    min_dist = np.min(distances)
                    best_idx = np.argmin(distances)

                    # 实时判断识别结果
                    if min_dist <= tolerance and best_idx < len(recognizer.face_db.names):
                        name = recognizer.face_db.names[best_idx]
                        user_id = recognizer.face_db.user_ids[best_idx]
                        # 实时更新连续识别次数
                        continuous_recognitions[name] += 1
                        # 连续识别N次成功 → 触发签到
                        if continuous_recognitions[name] >= required_recognitions:
                            # 实时更新考勤
                            recognizer.face_db.update_attendance(user_id=user_id)
                            # 实时反馈：绿色框+已签到提示
                            color = (0, 255, 0)  # 绿色=已签到
                            result_frame = cv2_add_chinese_text(
                                result_frame,
                                text="✅ 已识别",
                                position=(xmin, ymin - 60),  # 调整位置避免重叠
                                text_color=color,
                                text_size=18
                            )
                        else:
                            # 未满足连续次数 → 黄色框+识别中提示
                            color = (0, 255, 255)  # 黄色=识别中
                            result_frame = cv2_add_chinese_text(
                                result_frame,
                                text=f"🔍 识别中({continuous_recognitions[name]}/{required_recognitions})",
                                position=(xmin, ymin - 60),
                                text_color=color,
                                text_size=18
                            )
                    else:
                        name = "Unknown"
                        color = (0, 0, 255)  # 红色=未知人脸
                        # 重置连续识别次数
                        for key in continuous_recognitions:
                            continuous_recognitions[key] = 0

                    # 实时绘制人脸框和姓名
                    cv2.rectangle(result_frame, (xmin, ymin), (xmax, ymax), color, 2)
                    cv2.putText(result_frame, name, (xmin, ymin-10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
        else:
            # 未检测到人脸 → 重置所有连续识别次数
            for key in continuous_recognitions:
                continuous_recognitions[key] = 0

        # 6. 实时显示帧率（监控流畅度）
        fps = 1 / (time.time() - current_time + 1e-6)
        cv2.putText(result_frame, f"FPS: {fps:.0f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

        # 7. 显示实时画面
        cv2.imshow("Real-Time Face Recognition (Press 'q' to Exit)", result_frame)

        # 8. 退出控制（按q键即时退出）
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("📤 退出实时识别")
            break

    # ---------------------- 释放资源 ----------------------
    cap.release()
    cv2.destroyAllWindows()
    print("✅ 资源已释放")

# ---------------------- 运行实时识别 ----------------------
if __name__ == "__main__":
    real_time_face_recognition(
        camera_index=0,          # 摄像头索引（0=默认，1=外接）
        required_recognitions=30  # 连续2次识别成功即签到（减少等待时间，更实时）
    )
