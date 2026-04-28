import datetime
import os
import pickle
from turtle import pd

from PyQt5.Qt import *
from PyQt5.QtGui import QImage, QIcon
from load_local_database import FaceDatabaseLoader
import numpy as np


class CenteredImageDelegate(QStyledItemDelegate):
    def initStyleOption(self, option, index):
        super().initStyleOption(option, index)
        option.displayAlignment = Qt.AlignCenter
class Face_data_show:
    def __init__(self):
        self.flag_select_row = False
        # 初始化本地数据库加载器
        self.loader = FaceDatabaseLoader(database_path="face_database")
        self.user_ids, self.names, self.classes, self.teles, self.face_encodings, self.face_images = None, None, None, None, None, None
        # 定义考勤数据文件路径
        self.attendance_file = os.path.join(r"face_database\attendance", "attendance.bin")
        self.local_database_update()

    def local_database_update(self):
        """Load face data from local .bin files and sync attendance data."""
        success = self.loader.load_face_database()
        if success:
            self.user_ids, self.names, self.classes, self.teles, self.face_encodings, self.face_images = self.loader.get_face_data()
            print("\nLoaded Face Data Summary:")
            print(f"User IDs: {self.user_ids}")
            print(f"Names: {self.names}")
            print(f"Classes: {self.classes}")
            print(f"Telephones: {self.teles}")
            print(f"Face Encodings Shape: {self.face_encodings.shape}")
            print(f"Face Images Shape: {self.face_images.shape}")
            # 同步考勤数据
            self.sync_attendance_data()
        else:
            print("本地数据库加载失败")

    def sync_attendance_data(self):
        """Synchronize attendance.bin with current user_ids, names, and classes."""
        if self.user_ids is None:
            print("本地人脸数据库未加载，无法同步考勤数据")
            return

        # 加载现有考勤数据
        if os.path.exists(self.attendance_file):
            try:
                with open(self.attendance_file, "rb") as f:
                    records = pickle.load(f)
            except Exception as e:
                print(f"加载考勤文件失败：{str(e)}")
                records = []
        else:
            records = []

        # 创建当前用户字典
        current_users = {uid: {"name": name, "cls": cls} for uid, name, cls in zip(self.user_ids, self.names, self.classes)}

        # 更新考勤记录：保留有效用户，添加新用户，删除不存在的用户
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
        self.update_attendance_file(attendance_data=new_records)
        print("考勤数据同步完成")

    def modify_data(self, num, update_data, id):
        """
        Modify face data in local .bin file and attendance.bin.

        Args:
            num (int): Index of field to modify (0 for name, 1 for cls, 2 for id).
            update_data (str): New value for the field.
            id (str): Current user ID to modify.

        Returns:
            bool: True if modification is successful, False otherwise.
        """
        tw_title = ["id", "name", "cls", "tele"]
        print(f"修改字段: {tw_title[num]}, 新值: {update_data}, 当前 ID: {id}")
        save_dir = "face_database"
        old_file_path = os.path.join(save_dir, f"{id}.bin")

        # 验证当前 ID 存在
        if not os.path.exists(old_file_path):
            print(f"错误：未找到 {old_file_path}")
            return False

        # 加载当前 .bin 文件
        try:
            with open(old_file_path, "rb") as f:
                data = pickle.load(f)
        except Exception as e:
            print(f"加载 {old_file_path} 失败：{str(e)}")
            return False

        # 处理 id 修改
        if num == 0:  # 修改 id
            new_id = update_data
            new_file_path = os.path.join(save_dir, f"{new_id}.bin")
            # 检查新 id 是否已存在
            if os.path.exists(new_file_path):
                print(f"错误：ID {new_id} 已存在")
                return False
            # 更新 user_id 并保存到新文件
            data["user_id"] = new_id
            try:
                with open(new_file_path, "wb") as f:
                    pickle.dump(data, f)
                # 删除旧文件
                os.remove(old_file_path)
                print(f"成功将 {old_file_path} 重命名为 {new_file_path}")
            except Exception as e:
                print(f"更新 ID 失败：{str(e)}")
                return False
        else:
            # 修改 name 或 cls
            if num == 1:
                data["name"] = update_data
            elif num == 2:
                data["cls"] = update_data
            elif num == 3:
                data["tele"] = update_data
            # 保存更新后的数据
            try:
                with open(old_file_path, "wb") as f:
                    pickle.dump(data, f)
                print(f"成功更新 {old_file_path} 的 {tw_title[num]}")
            except Exception as e:
                print(f"更新 {old_file_path} 失败：{str(e)}")
                return False

        # 更新 attendance.bin
        try:
            if os.path.exists(self.attendance_file):
                with open(self.attendance_file, "rb") as f:
                    attendance_data = pickle.load(f)
                # 更新考勤记录
                for record in attendance_data:
                    if record["user_id"] == id:
                        if num == 0:
                            record["name"] = update_data
                        elif num == 1:
                            record["cls"] = update_data
                        elif num == 2:
                            record["user_id"] = new_id
                with open(self.attendance_file, "wb") as f:
                    pickle.dump(attendance_data, f)
                print(f"成功更新 {self.attendance_file} 的 {tw_title[num]}")
        except Exception as e:
            print(f"更新 {self.attendance_file} 失败：{str(e)}")
            # 继续执行，不返回 False（考勤文件更新可选）

        # # 重新加载数据库以同步内存数据
        # self.local_database_update()
        return True


    def update_attendance_file(self, user_id=None, delete=False, attendance_data=None):
        """Update or delete attendance records in attendance.bin."""
        if os.path.exists(self.attendance_file):
            try:
                with open(self.attendance_file, "rb") as f:
                    records = pickle.load(f)
            except Exception as e:
                print(f"加载考勤文件失败：{str(e)}")
                records = []
        else:
            records = []

        if delete and user_id:
            records = [r for r in records if r["user_id"] != user_id]
        elif attendance_data:
            records = attendance_data

        try:
            with open(self.attendance_file, "wb") as f:
                pickle.dump(records, f)
            print(f"更新考勤文件：{self.attendance_file}")
        except Exception as e:
            print(f"保存考勤文件失败：{str(e)}")

        return records

    def array_to_qicon(self, image_array):
        """Convert NumPy image array to QIcon."""
        height, width, channel = image_array.shape
        q_image = QImage(image_array.data, width, height, width * channel, QImage.Format_BGR888)
        q_pixmap = QPixmap.fromImage(q_image)
        q_icon = QIcon(q_pixmap)
        return q_icon

    def tablewidget(self, table):
        """从本地数据库填充表格控件的人脸数据。"""
        self.table_widget = table
        if self.user_ids is None or len(self.user_ids) == 0:
            print("本地数据库为空，无法初始化表格")
            table.setRowCount(0)
            return

        count = len(self.user_ids)
        table.setRowCount(count)
        table.setColumnCount(6)
        table.setHorizontalHeaderLabels(["标识码", "姓名", "身份", '电话号码', "人脸特征", "人脸照片"])
        table.setIconSize(QSize(100, 100))

        # 设置列宽和行高
        for i in range(count):
            table.setRowHeight(i, 92)
        table.setColumnWidth(4, 100)  # 确保图片列宽度与图标大小匹配

        for i in range(count):
            for j in range(6):
                if j < 5:  # 文本列
                    item = QTableWidgetItem()
                    try:
                        if j == 0:
                            item.setText(self.user_ids[i])
                        elif j == 1:
                            item.setText(self.names[i])
                        elif j == 2:
                            item.setText(self.classes[i])
                        elif j == 3:
                            item.setText(self.teles[i])
                        elif j == 4:
                            item.setText(str(self.face_encodings[i]))
                        item.setTextAlignment(Qt.AlignCenter)
                        table.setItem(i, j, item)
                    except Exception as e:
                        print(f"加载第 {i} 行第 {j} 列数据失败：{str(e)}")
                else:  # 图片列
                    try:
                        img_np = self.face_images[i]
                        icon = self.array_to_qicon(img_np)
                        # 使用 QLabel 作为自定义 item 来居中显示图片
                        label = QLabel()
                        pixmap = icon.pixmap(QSize(100, 100))
                        label.setPixmap(pixmap.scaled(100, 100, Qt.KeepAspectRatio, Qt.SmoothTransformation))
                        label.setAlignment(Qt.AlignCenter)
                        table.setCellWidget(i, j, label)
                    except Exception as e:
                        print(f"加载第 {i} 行第 {j} 列图片失败：{str(e)}")

        print("表格初始化成功")

    def tablewidget_update(self, row, user_id, name, cls, tele, feature=None, image=None):
        """Update a row in the face database and sync with attendance table."""
        # 更新内存中的数据
        index = np.where(self.user_ids == user_id)[0]
        if len(index) == 0:
            print(f"错误：学号 {user_id} 不存在")
            return False

        index = index[0]
        self.user_ids[index] = user_id
        self.names[index] = name
        self.classes[index] = cls
        self.teles[index] = tele
        if feature is not None:
            self.face_encodings[index] = feature
        if image is not None:
            self.face_images[index] = image

        # 更新 .bin 文件
        bin_file = os.path.join("face_database", f"{user_id}.bin")
        try:
            with open(bin_file, "wb") as f:
                pickle.dump({
                    "user_id": user_id,
                    "name": name,
                    "cls": cls,
                    "tele": tele,
                    "feature": self.face_encodings[index],
                    "image": self.face_images[index]
                }, f)
            print(f"更新文件：{bin_file}")
        except Exception as e:
            print(f"更新文件 {bin_file} 失败：{str(e)}")
            return False

        # 同步考勤数据
        self.sync_attendance_data()

        # 刷新表格
        self.tablewidget(self.table_widget)
        self.tableview(self.table)
        return True

    def tablewidget_del(self):
        """Delete selected rows from local database and update both tables."""
        data_del = self.getSelectedRowsContent()
        if data_del:
            for row_content in data_del:
                user_id = row_content[0]
                # 删除 .bin 文件
                bin_file = os.path.join("face_database", f"{user_id}.bin")
                try:
                    if os.path.exists(bin_file):
                        os.remove(bin_file)
                        print(f"已删除文件：{bin_file}")
                    else:
                        print(f"文件不存在：{bin_file}")
                except Exception as e:
                    print(f"删除文件 {bin_file} 失败：{str(e)}")

                # 删除考勤记录
                self.update_attendance_file(user_id=user_id, delete=True)

            # 重新加载数据库
            self.local_database_update()
            # 刷新表格
            self.tablewidget(self.table_widget)
            # self.tableview(self.table)
            return [data[1] for data in data_del]
        else:
            return False

    def filter_tw_Data(self, search_edit_text):
        """Filter table widget rows based on search text."""
        keyword = search_edit_text.strip().lower()
        if not keyword:
            for i in range(self.table_widget.rowCount()):
                self.table_widget.setRowHidden(i, False)
            return

        for i in range(self.table_widget.rowCount()):
            # 只获取第 1 列（姓名）和第 2 列（电话号码）的文本内容
            row_data = []
            for j in range(self.table_widget.columnCount() - 1):  # 跳过最后一列（人脸照片列）
                item = self.table_widget.item(i, j)
                row_data.append(item.text().lower() if item else "")
            row_data_temp = "".join(row_data[1:3])  # 仅拼接姓名和班级
            if keyword in row_data_temp:
                self.table_widget.setRowHidden(i, False)
            else:
                self.table_widget.setRowHidden(i, True)

    def getSelectedRowsContent(self):
        """Get content of selected rows in the table widget."""
        data_del = []
        selected_indexes = self.table_widget.selectedIndexes()
        if selected_indexes:
            self.flag_select_row = True
            selected_rows = set(index.row() for index in selected_indexes)
            col_count = self.table_widget.columnCount()
            selected_rows_content = []

            for row in selected_rows:
                row_content = []
                for column in range(col_count):
                    item = self.table_widget.item(row, column)
                    row_content.append(item.text() if item else "")
                selected_rows_content.append(row_content)

            for row_content in selected_rows_content:
                data_del.append(row_content)
        return data_del

    def tableview(self, table):
        """从 attendance.bin 填充考勤表数据"""
        self.table = table
        if self.user_ids is None:
            print("本地人脸数据库未加载，无法初始化考勤表")
            table.setRowCount(0)
            return

        # 加载考勤数据
        result = []
        if os.path.exists(self.attendance_file):
            try:
                with open(self.attendance_file, "rb") as f:
                    result = pickle.load(f)
                print("加载考勤数据成功")
            except Exception as e:
                print(f"加载考勤数据失败：{str(e)}")
                # 加载失败时不重置数据，仅使用空列表
        else:
            # 仅在文件不存在时初始化考勤记录
            print(f"考勤文件 {self.attendance_file} 不存在，初始化考勤数据")
            result = [
                {"user_id": self.user_ids[i], "name": self.names[i], "cls": self.classes[i],
                 "is_arrived": "未签到", "arrival_time": ""}
                for i in range(len(self.user_ids))
            ]
            self.update_attendance_file(attendance_data=result)

        count = len(result)
        tableModel = QStandardItemModel(count, 5)
        tableModel.setHorizontalHeaderLabels(["学号", "姓名", "班级", "是否签到", "签到时间"])

        for i in range(count):
            for j in range(5):
                if result[i] is not None:
                    if j == 0:
                        item = QStandardItem(result[i]["user_id"])
                    elif j == 1:
                        item = QStandardItem(result[i]["name"])
                    elif j == 2:
                        item = QStandardItem(result[i]["cls"])
                    elif j == 3:
                        item = QStandardItem(result[i]["is_arrived"])
                    elif j == 4:
                        item = QStandardItem(result[i]["arrival_time"])
                    tableModel.setItem(i, j, item)
                    item.setTextAlignment(Qt.AlignCenter)

        self.tableview_find(tableModel)
        print("考勤表初始化成功")

    def tableview_find(self, model):
        """Set up proxy model for filtering attendance table."""
        self.proxy_model = QSortFilterProxyModel()
        self.proxy_model.setSourceModel(model)
        self.proxy_model.setFilterCaseSensitivity(Qt.CaseInsensitive)
        self.table.setModel(self.proxy_model)

    def filter_tv_Data(self, lineEdit_search_text):
        """Filter attendance table based on search text."""
        keyword = lineEdit_search_text.strip()
        if keyword.isdigit():
            self.proxy_model.setFilterKeyColumn(2)  # 搜索班级
        else:
            self.proxy_model.setFilterKeyColumn(1)  # 搜索姓名
        self.proxy_model.setFilterRegExp(keyword)

    def find_data(self, names):
        """Find face data by names from local database."""
        results = []
        if self.user_ids is None:
            print("本地数据库未加载")
            return results

        for name in names:
            matches = [(self.user_ids[i], self.names[i], self.classes[i])
                       for i in range(len(self.names)) if self.names[i].lower() == name.lower()]
            results.extend(matches)
        return results