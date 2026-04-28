import os
import pickle

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Assuming Face_Encoding and FaceDatabaseLoader are defined elsewhere
from encoding import Face_Encoding
from load_local_database import FaceDatabaseLoader
from face_database import Face_data_show

class Facenet_recognize:
    def __init__(self):
        # super(Facenet_recognize, self).__init__()  # Not needed if not inheriting
        # 人脸编码器
        self.face_encoding = Face_Encoding()
        # 每张人脸下一次应该识别成功的次数
        self.recognition_counts = None
        # 人脸名字和其各自的识别次数
        self.face_recognition_counts = None
        # 人脸识别姓名缓存
        self.face_names_temp = []
        self.detect_image_called = 0
        self.red = (0, 0, 255)
        self.green = (0, 255, 0)
        self.yellow = (0, 255, 255)
        # 连续识别的次数
        self.count = 3
        self.count_temp = 0
        # # 加载人脸数据库
        # self.loader = FaceDatabaseLoader(database_path="face_database")
        # 初始化人脸数据库和其在列表上的显示
        self.face_data_show = Face_data_show()
        self.user_ids, self.names, self.classes, self.teles, self.face_encodings, self.face_images = (self.face_data_show.user_ids,
                                                                                          self.face_data_show.names, self.face_data_show.classes,
                                                                                          self.face_data_show.teles, self.face_data_show.face_encodings,
                                                                                          self.face_data_show.face_images)
        # self.face_data_show.local_database_update()
        # 每张人脸下一次应该识别成功的次数
        self.recognition_counts = [0 for i in range(len(self.face_data_show.names))]
        # 人脸名字和其各自的识别次数
        self.face_recognition_counts = dict(zip(self.face_data_show.names, self.recognition_counts))

        self.attendance_file = os.path.join("face_database", "attendance.bin")

    def local_database_update(self):
        try:
            """Load face data from local .bin files and sync attendance data."""
            self.face_data_show.local_database_update()
            self.user_ids, self.names, self.classes, self.face_encodings, self.face_images = (
                self.face_data_show.user_ids,
                self.face_data_show.names, self.face_data_show.classes,
                self.face_data_show.face_encodings, self.face_data_show.face_images)
            print("\nLoaded Face Data Summary:")
            print(f"User IDs: {self.user_ids}")
            print(f"Names: {self.names}")
            print(f"Classes: {self.classes}")
            print(f"Face Encodings Shape: {self.face_encodings.shape}")
            print(f"Face Images Shape: {self.face_images.shape}")
            print("数据库更新成功")
        except Exception as e:
            print("数据库更新失败：", e)

    def check_attendance(self, person_id):
        if person_id in self.face_recognition_counts and self.face_recognition_counts[person_id] == self.count:
            return True
        return False

    def face_distance(self, face_encodings, face_to_compare):
        if len(face_encodings) == 0:
            return np.empty((0))
        return np.linalg.norm(face_encodings - face_to_compare, axis=1)

    def cosine_similarity(self, vec1, vec2):
        dot_product = np.dot(vec1, vec2)
        norm_vec1 = np.linalg.norm(vec1)
        norm_vec2 = np.linalg.norm(vec2)
        similarity = dot_product / (norm_vec1 * norm_vec2)
        return similarity

    def compare_faces(self, known_face_encodings, face_encoding_to_check, tolerance=1.0):
        dis = self.face_distance(known_face_encodings, face_encoding_to_check)
        return list(dis <= tolerance), dis

    def compare_faces_1(self, known_face_encodings, face_encoding_to_check, tolerance=0.0):
        dis = np.array([])
        for known_fe in known_face_encodings:
            dis = np.append(dis, self.cosine_similarity(known_fe, face_encoding_to_check))
        return list(dis > tolerance), dis

    def cv2ImgAddText(self, img, label, left, top, textColor=(255, 255, 255)):
        img = Image.fromarray(np.uint8(img))
        # 设置字体
        font = ImageFont.truetype(font='model_data/simhei.ttf', size=20)
        draw = ImageDraw.Draw(img)
        label = label.encode('utf-8')
        draw.text((left, top), str(label, 'UTF-8'), fill=textColor, font=font)
        # Convert back to NumPy array and ensure it's writable
        img = np.asarray(img, dtype=np.uint8).copy()  # Create a writable copy
        return img

    def recognize_image(self, img, boxes, temp):
        print(self.names)
        # 用来准备后面的绘图
        img_co = img.copy()  # Ensure img_co is a writable copy
        # 人脸编码
        faces_feature = []
        for face in temp:
            face_feature = self.face_encoding.encode_reface(face)
            faces_feature.append(face_feature)

        # 人脸比较
        face_names = []
        face_dis = []
        for face_fe in faces_feature:
            matches, face_distances = self.compare_faces(self.face_encodings, face_fe, tolerance=0.8)
            name = "Unknown"
            best_match_index = np.argmin(face_distances)
            if matches[best_match_index]:
                name = self.names[best_match_index]
                if name in self.face_recognition_counts:
                    if self.face_recognition_counts[name] <= self.count:
                        self.face_recognition_counts[name] += 1
            face_names.append(name)
            face_dis.append(min(face_distances))

        # 人脸确认
        if self.detect_image_called > 1:
            print("self.detect_image_called", self.detect_image_called)
            result = [0 if x != y else x for x, y in zip(self.face_recognition_counts.values(), self.recognition_counts)]
            self.face_recognition_counts = {index: value for index, value in zip(self.face_recognition_counts.keys(), result)}
            print("人脸识别计数2：", self.face_recognition_counts.values())
        if any(x >= 1 for x in self.face_recognition_counts.values()):
            self.recognition_counts = [i + 1 if i < self.count + 1 else i for i in self.face_recognition_counts.values()]
            self.detect_image_called = 2
            print("人脸识别计数1：", self.face_recognition_counts.values(), self.recognition_counts)
        else:
            self.detect_image_called = 0

        # 在原来的图片中显示结果

            # 在原来的图片中显示结果
        for i in range(boxes.shape[0]):
            xmin, ymin, xmax, ymax = boxes[i, :4].astype(int)
            # 调整人脸框
            face_width = xmax - xmin
            new_face_width = int(face_width)
            new_xmin = max(0, xmin - (new_face_width - face_width) // 2)
            new_xmax = min(img_co.shape[1] - 1, xmax + (new_face_width - face_width) // 2)

            # 确定人脸框颜色和签到状态
            face_color = self.red  # Default for "Unknown"
            signed_in = False
            if face_names[i] != "Unknown":
                if self.face_recognition_counts[face_names[i]] >= self.count:
                    face_color = self.green
                    signed_in = True
                else:
                    face_color = self.yellow

            # 绘制高级人脸框 (类似 YOLO 的风格)
            thickness = 2
            # 绘制外层阴影效果
            shadow_offset = 2
            cv2.rectangle(img_co, (new_xmin + shadow_offset, ymin + shadow_offset),
                              (new_xmax + shadow_offset, ymax + shadow_offset), (50, 50, 50), thickness + 2)
            # 绘制主框
            cv2.rectangle(img_co, (new_xmin, ymin), (new_xmax, ymax), face_color, thickness)
            # 添加顶部颜色条 (类似 YOLO 的标签条)
            bar_height = 20
            cv2.rectangle(img_co, (new_xmin, ymin - bar_height), (new_xmax, ymin), face_color, -1)

            # 如果已签到，在人脸框上方添加“已签到”文本
            if signed_in:
                signed_text = "已签到"
                img_co = self.cv2ImgAddText(img_co, signed_text, new_xmin + 5, ymin - bar_height - 25,
                                                textColor=face_color)

            # 添加人脸名称文本 (在框内顶部颜色条上)
            img_co = self.cv2ImgAddText(img_co, face_names[i], new_xmin + 5, ymin - bar_height + 2,
                                            textColor=(255, 255, 255))
            print("face_name：" + str(i), face_names[i], "face_distance:", face_dis[i])

        # 检查人脸识别的状态
        faces_name_temp = []
        for person_id in face_names:
            flag = self.check_attendance(person_id)
            if flag:
                faces_name_temp.append(person_id)
        return img_co, faces_name_temp