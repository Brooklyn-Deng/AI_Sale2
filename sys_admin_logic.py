import re
import sys
import os
import shutil
import pickle
import time
import datetime
import cv2
import numpy as np
from PIL import Image
import pandas as pd
import openpyxl
from PyQt5 import QtCore, QtGui, QtWidgets
from PyQt5.Qt import *
from ui_py.sys_admin import Ui_MainWindow_admin  # 原始UI类（不修改）
from detection.face_detect import MTCNN
import facenet_recognizer
from PyQt5.QtWidgets import (QDialog, QFormLayout, QComboBox, QLineEdit,
                             QPushButton, QLabel, QFileDialog, QGridLayout,
                             QMessageBox, QAbstractItemView, QHeaderView)
from PyQt5.QtCore import Qt
import os
from face_database import Face_data_show
import data_operation
class ProductAddDialog(QDialog):
    """商品信息添加弹窗：用于填写商品类别、名称、价格、数量，选择图片"""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("添加商品信息")
        self.setFixedSize(400, 400)  # 固定弹窗大小
        self.product_info = {}  # 存储商品信息（最终返回给主类）
        self.image_path = ""    # 存储选中的图片路径
        self._init_ui()         # 初始化弹窗界面

    def _init_ui(self):
        """初始化弹窗内的控件和布局"""
        # 1. 创建布局（网格布局，更整齐）
        layout = QGridLayout()
        layout.setSpacing(15)  # 控件间距
        layout.setContentsMargins(30, 20, 30, 20)  # 内边距

        # 2. 商品类别（下拉选择）
        self.category_label = QLabel("商品类别：")
        self.category_combo = QComboBox()
        # 预设常见类别（可根据需求扩展）
        self.category_combo.addItems(["零食", "泡面", "生活用品", "饮料"])
        layout.addWidget(self.category_label, 0, 0, 1, 1)  # 行0列0，占1行1列
        layout.addWidget(self.category_combo, 0, 1, 1, 1)

        # 3. 商品名称（文本输入）
        self.name_label = QLabel("商品名称：")
        self.name_edit = QLineEdit()
        self.name_edit.setPlaceholderText("请输入商品名称")
        layout.addWidget(self.name_label, 1, 0, 1, 1)
        layout.addWidget(self.name_edit, 1, 1, 1, 1)

        # 4. 商品价格（数字输入，带校验）
        self.price_label = QLabel("商品价格（元）：")
        self.price_edit = QLineEdit()
        self.price_edit.setPlaceholderText("请输入数字（如99.9）")
        # 限制仅输入数字和小数点
        self.price_edit.setValidator(QtGui.QDoubleValidator(0.01, 999999.99, 2))
        layout.addWidget(self.price_label, 2, 0, 1, 1)
        layout.addWidget(self.price_edit, 2, 1, 1, 1)

        # 5. 商品数量（整数输入，带校验）
        self.quantity_label = QLabel("商品数量：")
        self.quantity_edit = QLineEdit()
        self.quantity_edit.setPlaceholderText("请输入整数（如10）")
        # 限制仅输入正整数
        self.quantity_edit.setValidator(QtGui.QIntValidator(1, 9999))
        layout.addWidget(self.quantity_label, 3, 0, 1, 1)
        layout.addWidget(self.quantity_edit, 3, 1, 1, 1)

        # 6. 商品图片（选择+预览）
        self.image_label = QLabel("商品图片：")
        self.image_btn = QPushButton("选择图片")
        self.image_btn.clicked.connect(self._select_image)  # 绑定选择图片事件
        # 图片预览标签（显示缩略图）
        self.preview_label = QLabel("未选择图片")
        self.preview_label.setAlignment(Qt.AlignCenter)
        self.preview_label.setStyleSheet("border: 1px dashed #ccc;")  # 虚线边框
        self.preview_label.setFixedSize(120, 80)  # 固定预览大小

        layout.addWidget(self.image_label, 4, 0, 1, 1)
        layout.addWidget(self.image_btn, 4, 1, 1, 1)
        layout.addWidget(self.preview_label, 5, 0, 1, 3, Qt.AlignCenter)  # 跨2列居中

        # 7. 保存/取消按钮（横向布局）
        btn_layout = QGridLayout()
        self.save_btn = QPushButton("保存")
        self.save_btn.clicked.connect(self._save_product_info)  # 绑定保存事件
        self.cancel_btn = QPushButton("取消")
        self.cancel_btn.clicked.connect(self.reject)  # 关闭弹窗

        btn_layout.addWidget(self.save_btn, 0, 0, 1, 1)
        btn_layout.addWidget(self.cancel_btn, 0, 1, 1, 1)
        btn_layout.setColumnStretch(0, 1)
        btn_layout.setColumnStretch(1, 1)
        layout.addLayout(btn_layout, 6, 0, 1, 2)

        # 设置弹窗布局
        self.setLayout(layout)

    def _select_image(self):
        """选择本地图片并预览"""
        # 打开文件选择对话框（仅允许图片格式）
        file_path, _ = QFileDialog.getOpenFileName(
            self, "选择商品图片", "",
            "Image Files (*.png *.jpg *.jpeg *.bmp)"  # 支持的图片格式
        )
        if file_path:
            self.image_path = file_path
            # 显示图片预览（缩放适配标签大小）
            pixmap = QtGui.QPixmap(file_path).scaled(
                self.preview_label.size(),
                Qt.KeepAspectRatio,
                Qt.SmoothTransformation  # 平滑缩放
            )
            self.preview_label.setPixmap(pixmap)
            self.preview_label.setText("")  # 清空“未选择图片”文本

    def _save_product_info(self):
        """校验并收集商品信息，关闭弹窗返回结果"""
        # 1. 收集输入值
        product_category = self.category_combo.currentText().strip()
        product_name = self.name_edit.text().strip()
        product_price = self.price_edit.text().strip()
        product_quantity = self.quantity_edit.text().strip()

        # 2. 校验必填项（防止空值）
        if not (product_name and product_price and product_quantity and self.image_path):
            QMessageBox.warning(self, "输入错误", "请填写完整商品信息并选择图片！")
            return

        # 3. 格式转换（价格→浮点数，数量→整数）
        try:
            product_price = float(product_price)
            product_quantity = int(product_quantity)
        except Exception:
            QMessageBox.warning(self, "格式错误", "价格/数量格式不正确！")
            return

        # 4. 读取图片为二进制数据（避免路径依赖，直接存数据）
        try:
            with open(self.image_path, "rb") as f:
                product_image_data = f.read()  # 图片二进制数据
        except Exception as e:
            QMessageBox.warning(self, "图片错误", f"读取图片失败：{str(e)}")
            return

        # 5. 组装商品信息字典
        self.product_info = {
            "category": product_category,       # 商品类别
            "name": product_name,               # 商品名称
            "price": product_price,             # 商品价格（浮点数）
            "quantity": product_quantity,       # 商品数量（整数）
            "image_data": product_image_data,   # 商品图片二进制数据
            "image_ext": os.path.splitext(self.image_path)[1],  # 图片后缀（如.png）
            "create_time": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")  # 创建时间
        }

        # 6. 确认保存，关闭弹窗
        QMessageBox.information(self, "提示", "商品信息填写完成，即将保存！")
        self.accept()  # 关闭弹窗并返回成功状态

class FaceInfoAttendanceRegistration(QtWidgets.QMainWindow, Ui_MainWindow_admin):
    # ---------------------- 新增：自定义关闭信号 ----------------------
    closed = QtCore.pyqtSignal()  # 窗口关闭时发送此信号，通知主登录窗口
    """
    整合三大核心功能的独立界面类：
    1. 人脸信息管理（列表显示、搜索、删除、修改）
    2. 考勤表格管理（列表显示、搜索、Excel导出）
    3. 人脸录入（摄像头拍照、特征提取、本地保存）
    4. 商品管理 + 购买记录显示（tableWidget_3）+ 购买记录搜索
    """
    def __init__(self, parent=None):
        super().__init__(parent)
        # 1. 初始化原始UI（绑定界面组件）
        self.setupUi(self)
        # 2. 基础配置（窗口、路径、UI组件状态）
        self._init_basic_config()
        # 3. 核心实例初始化（检测器、识别器、数据库）
        self._init_core_instances()
        # 4. 绑定UI按钮与功能（信号槽）
        self._bind_ui_signals()
        # 5. 初始化临时变量（人脸特征、摄像头状态等）
        self._init_temp_vars()
        # 新增：初始化时加载商品数据到tableWidget_2 + 购买记录到tableWidget_3
        self._load_product_to_table()
        self._load_transactions_to_table3()  # 加载购买记录到tableWidget_3
        self.current_frame = None

    # ------------------------------ 1. 基础配置初始化（新增tableWidget_3配置） ------------------------------
    def _init_basic_config(self):
        """窗口、路径、UI组件基础设置（含tableWidget_3配置）"""
        # 窗口配置
        self.setWindowFlags(self.windowFlags() & ~QtCore.Qt.WindowMaximizeButtonHint)  # 禁用最大化
        self.setWindowTitle("智能零售管理系统")

        # 路径配置（确保目录存在）
        self.face_feature_dir = "Face_feature_get"  # 临时人脸特征目录
        self.face_db_dir = "face_database"          # 人脸数据库目录
        self.attendance_dir = os.path.join(self.face_db_dir, "attendance")  # 考勤目录
        self.faces_save_dir = os.path.join(self.face_db_dir, "faces")       # 人脸图片目录
        self.product_db_dir = "product_database"    # 商品数据库目录
        self.transaction_dir = os.path.join(self.product_db_dir, "Transaction")  # 购买记录目录
        # 确保所有目录存在
        for dir_path in [self.face_feature_dir, self.face_db_dir, self.attendance_dir,
                        self.faces_save_dir, self.product_db_dir, self.transaction_dir]:
            if not os.path.exists(dir_path):
                os.makedirs(dir_path)

        # UI组件初始状态
        # 图像显示组件自适应
        self.label_camera.setScaledContents(True)
        self.label_photo.setScaledContents(True)
        self.label_face.setScaledContents(True)
        # 表格列宽自适应（原有表格）
        self.tableWidget.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.tableWidget_2.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        # 新增：tableWidget_3（购买记录表格）配置
        self._init_tableWidget_3()  # 单独初始化购买记录表格

        # 按钮状态（初始摄像头关闭）
        self.button_open.setEnabled(True)
        self.button_close.setEnabled(False)

        # 提示框配置
        self.msg_box = QMessageBox(self)
        self.msg_box.setWindowTitle("提示")
        self.timer = QTimer()
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self.msg_box.close)

        # 导出标记（判断Excel是否导出成功）
        self.IsExport = False

        # ---------------------- 原有：初始化商品表格（tableWidget_2） ----------------------
        # 设置列数：6个显示列 + 1个隐藏列（存储bin文件路径，用于删除/修改）
        self.tableWidget_2.setColumnCount(7)
        self.tableWidget_2.setHorizontalHeaderLabels([
            "商品类别", "商品名称", "价格（元）", "数量（件）", "商品图片", "创建时间", "bin文件路径"
        ])
        self.tableWidget_2.setColumnHidden(6, True)  # 隐藏bin路径列
        self.tableWidget_2.setColumnWidth(4, 120)  # 商品图片列宽度固定120px
        self.tableWidget_2.setSelectionBehavior(QAbstractItemView.SelectRows)  # 整行选中

        # ---------------------- 新增：搜索框提示 ----------------------
        self.lineEdit_name_2.setPlaceholderText("输入购买者姓名/ID 或 商品名称/类别 搜索...")

    def _init_tableWidget_3(self):
        """单独初始化tableWidget_3（购买记录表格）"""
        # 列设置：6列（交易汇总信息）
        self.tableWidget_3.setColumnCount(6)
        self.tableWidget_3.setHorizontalHeaderLabels([
            "交易ID", "购买者", "购买时间", "商品种类数", "总价格(元)", "操作"
        ])
        # 表格样式配置
        self.tableWidget_3.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.tableWidget_3.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)  # 交易ID自适应宽度
        self.tableWidget_3.setEditTriggers(QAbstractItemView.NoEditTriggers)  # 禁止编辑
        self.tableWidget_3.setSelectionBehavior(QAbstractItemView.SelectRows)  # 整行选中
        self.tableWidget_3.setRowHeight(0, 40)  # 行高统一40px

    # ---------------------- 新增：tableWidget_3（购买记录）核心功能（含搜索） ----------------------
    def _load_transactions_to_table3(self):
        """加载购买记录到tableWidget_3（一次购买一行，汇总显示），并存储完整交易数据用于搜索"""
        self.tableWidget_3.setRowCount(0)  # 清空表格现有数据

        # 若交易目录不存在或无文件，提示并返回
        if not os.path.exists(self.transaction_dir):
            QMessageBox.information(self, "提示", "暂无购买记录！")
            return

        # 获取所有交易bin文件（排除非bin文件）
        transaction_files = [f for f in os.listdir(self.transaction_dir) if f.endswith(".bin")]
        if not transaction_files:
            QMessageBox.information(self, "提示", "暂无购买记录！")
            return

        # 遍历所有交易文件，逐个解析并添加到表格
        for filename in transaction_files:
            file_path = os.path.join(self.transaction_dir, filename)
            try:
                # 反序列化读取交易数据
                with open(file_path, "rb") as f:
                    transaction = pickle.load(f)

                # 校验交易数据完整性（必须包含三大核心字段）
                required_keys = ["buyer_info", "transaction_summary", "transaction_details"]
                if not all(key in transaction for key in required_keys):
                    print(f"跳过无效购买记录文件：{filename}（缺失关键字段）")
                    continue

                # 提取交易核心信息
                ts = transaction["transaction_summary"]  # 交易汇总
                buyer = transaction["buyer_info"]        # 购买者信息
                transaction_id = ts.get("transaction_id", "未知ID")
                buyer_name = buyer.get("user_name", "未知用户")
                buy_time = ts.get("buy_time", "未知时间")
                total_products = ts.get("total_products", 0)  # 购买商品种类数
                total_price = ts.get("total_price", 0.0)      # 交易总价格

                # 新增表格行
                row = self.tableWidget_3.rowCount()
                self.tableWidget_3.insertRow(row)
                self.tableWidget_3.setRowHeight(row, 40)

                # 1. 交易ID（存储完整交易数据到Item的UserRole，用于后续搜索）
                item_id = QTableWidgetItem(transaction_id)
                item_id.setTextAlignment(Qt.AlignCenter)
                item_id.setData(Qt.UserRole, transaction)  # 关键：存储完整交易数据
                self.tableWidget_3.setItem(row, 0, item_id)

                # 2. 购买者
                item_buyer = QTableWidgetItem(buyer_name)
                item_buyer.setTextAlignment(Qt.AlignCenter)
                self.tableWidget_3.setItem(row, 1, item_buyer)

                # 3. 购买时间
                item_time = QTableWidgetItem(buy_time)
                item_time.setTextAlignment(Qt.AlignCenter)
                self.tableWidget_3.setItem(row, 2, item_time)

                # 4. 商品种类数
                item_count = QTableWidgetItem(str(total_products))
                item_count.setTextAlignment(Qt.AlignCenter)
                self.tableWidget_3.setItem(row, 3, item_count)

                # 5. 总价格（保留2位小数）
                item_total = QTableWidgetItem(f"{total_price:.2f}")
                item_total.setTextAlignment(Qt.AlignCenter)
                self.tableWidget_3.setItem(row, 4, item_total)

                # 6. 操作按钮（查看该次购买的商品明细）
                view_btn = QPushButton("查看详情")
                view_btn.setStyleSheet("background-color: #4CAF50; color: white; border: none; border-radius: 3px;")
                # 绑定按钮事件：传递当前交易数据到详情弹窗
                view_btn.clicked.connect(lambda _, t=transaction: self.show_transaction_details(t))
                # 将按钮放入表格单元格（需用容器承载按钮）
                btn_widget = QWidget()
                btn_layout = QHBoxLayout(btn_widget)
                btn_layout.setContentsMargins(5, 5, 5, 5)  # 调整按钮边距
                btn_layout.addWidget(view_btn)
                self.tableWidget_3.setCellWidget(row, 5, btn_widget)

            except Exception as e:
                print(f"解析购买记录文件失败：{filename}，错误：{str(e)}")
                continue

    def show_transaction_details(self, transaction):
        """弹窗显示单次购买的商品明细（点击tableWidget_3的“查看详情”触发）"""
        # 1. 创建详情弹窗
        dialog = QDialog(self)
        dialog.setWindowTitle(f"购买详情 - {transaction['transaction_summary']['transaction_id']}")
        dialog.resize(800, 500)  # 弹窗大小

        # 2. 创建详情表格（显示商品明细）
        detail_table = QTableWidget()
        detail_table.setColumnCount(7)
        detail_table.setHorizontalHeaderLabels([
            "商品名称", "商品类别", "单价(元)", "购买数量", "小计(元)", "原库存", "剩余库存"
        ])
        detail_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        detail_table.setEditTriggers(QAbstractItemView.NoEditTriggers)  # 禁止编辑
        detail_table.setRowHeight(0, 35)

        # 3. 填充商品明细数据
        details = transaction["transaction_details"]
        for idx, detail in enumerate(details):
            detail_table.insertRow(idx)
            # 3.1 商品名称
            item_name = QTableWidgetItem(detail["product_name"])
            item_name.setTextAlignment(Qt.AlignCenter)
            detail_table.setItem(idx, 0, item_name)
            # 3.2 商品类别
            item_cat = QTableWidgetItem(detail["product_category"])
            item_cat.setTextAlignment(Qt.AlignCenter)
            detail_table.setItem(idx, 1, item_cat)
            # 3.3 单价
            item_price = QTableWidgetItem(f"{detail['product_price']:.2f}")
            item_price.setTextAlignment(Qt.AlignCenter)
            detail_table.setItem(idx, 2, item_price)
            # 3.4 购买数量
            item_qty = QTableWidgetItem(str(detail["buy_quantity"]))
            item_qty.setTextAlignment(Qt.AlignCenter)
            detail_table.setItem(idx, 3, item_qty)
            # 3.5 小计
            item_sub = QTableWidgetItem(f"{detail['item_subtotal']:.2f}")
            item_sub.setTextAlignment(Qt.AlignCenter)
            detail_table.setItem(idx, 4, item_sub)
            # 3.6 原库存
            item_original = QTableWidgetItem(str(detail["original_stock"]))
            item_original.setTextAlignment(Qt.AlignCenter)
            detail_table.setItem(idx, 5, item_original)
            # 3.7 剩余库存
            item_remaining = QTableWidgetItem(str(detail["remaining_stock"]))
            item_remaining.setTextAlignment(Qt.AlignCenter)
            detail_table.setItem(idx, 6, item_remaining)

        # 4. 创建购买者信息标签（顶部显示）
        buyer = transaction["buyer_info"]
        ts = transaction["transaction_summary"]
        info_label = QLabel(
            f"购买者：{buyer['user_name']}（ID：{buyer['user_id']}） | "
            f"购买时间：{ts['buy_time']} | "
            f"总商品种类：{ts['total_products']} 种 | "
            f"交易总价格：{ts['total_price']:.2f} 元"
        )
        info_label.setStyleSheet("font-weight: bold; padding: 8px; background-color: #f5f5f5;")
        info_label.setAlignment(Qt.AlignLeft)

        # 5. 弹窗布局（标签+表格）
        dialog_layout = QVBoxLayout(dialog)
        dialog_layout.addWidget(info_label)
        dialog_layout.addWidget(detail_table)
        dialog_layout.setContentsMargins(10, 10, 10, 10)

        # 6. 显示弹窗
        dialog.exec_()

    def search_transactions(self):
        """
        购买记录搜索核心方法：
        - 从lineEdit_name_2获取关键词
        - 按「购买者（姓名/ID）」或「商品（名称/类别）」模糊匹配
        - 显示匹配行，隐藏不匹配行
        """
        # 1. 获取搜索关键词（转小写，忽略大小写匹配）
        keyword = self.lineEdit_name_2.text().strip().lower()
        row_count = self.tableWidget_3.rowCount()

        # 2. 关键词为空时，显示所有行并提示
        if not keyword:
            for row in range(row_count):
                self.tableWidget_3.setRowHidden(row, False)
            QMessageBox.information(self, "搜索提示", "关键词为空，已显示所有购买记录！")
            return

        # 3. 遍历所有行，筛选匹配记录
        matched_count = 0  # 统计匹配行数
        for row in range(row_count):
            # 3.1 获取当前行的完整交易数据（从交易ID Item的UserRole中读取）
            id_item = self.tableWidget_3.item(row, 0)
            if not id_item:
                self.tableWidget_3.setRowHidden(row, True)
                continue
            transaction = id_item.data(Qt.UserRole)  # 读取之前存储的完整交易数据
            if not transaction:
                self.tableWidget_3.setRowHidden(row, True)
                continue

            # 3.2 检查「购买者信息」是否匹配（姓名或ID包含关键词）
            buyer_info = transaction.get("buyer_info", {})
            buyer_name = buyer_info.get("user_name", "").lower()  # 购买者姓名
            buyer_id = buyer_info.get("user_id", "").lower()      # 购买者ID
            is_buyer_match = keyword in buyer_name or keyword in buyer_id

            # 3.3 检查「购买商品」是否匹配（商品名称或类别包含关键词）
            is_product_match = False
            transaction_details = transaction.get("transaction_details", [])  # 商品明细列表
            for product in transaction_details:
                product_name = product.get("product_name", "").lower()    # 商品名称
                product_cat = product.get("product_category", "").lower()  # 商品类别
                if keyword in product_name or keyword in product_cat:
                    is_product_match = True
                    break  # 只要有一个商品匹配，就判定为商品匹配

            # 3.4 控制行显示/隐藏（购买者或商品任一匹配则显示）
            if is_buyer_match or is_product_match:
                self.tableWidget_3.setRowHidden(row, False)
                matched_count += 1
            else:
                self.tableWidget_3.setRowHidden(row, True)

        # 4. 提示搜索结果
        QMessageBox.information(
            self, "搜索完成",
            f"搜索关键词：「{self.lineEdit_name_2.text().strip()}」\n"
            f"共找到 {matched_count} 条匹配记录！"
        )

    # ---------------------- 原有：商品管理（tableWidget_2）功能 ----------------------
    def _load_product_to_table(self):
        """加载product_database目录下的所有商品bin文件到tableWidget_2"""
        self.tableWidget_2.setRowCount(0)
        if not os.path.exists(self.product_db_dir):
            print("商品数据库目录不存在，无需加载")
            return

        for filename in os.listdir(self.product_db_dir):
            if filename.endswith(".bin") and "transaction" not in filename:
                bin_path = os.path.join(self.product_db_dir, filename)
                try:
                    with open(bin_path, "rb") as f:
                        product_info = pickle.load(f)

                    required_fields = ["category", "name", "price", "quantity", "image_data", "create_time"]
                    if not all(field in product_info for field in required_fields):
                        print(f"跳过无效文件：{filename}（缺失必要字段）")
                        continue

                    row = self.tableWidget_2.rowCount()
                    self.tableWidget_2.insertRow(row)

                    # 1. 商品类别
                    category_item = QTableWidgetItem(product_info["category"])
                    category_item.setFlags(category_item.flags() & ~Qt.ItemIsEditable)
                    category_item.setTextAlignment(Qt.AlignCenter)
                    self.tableWidget_2.setItem(row, 0, category_item)

                    # 2. 商品名称
                    name_item = QTableWidgetItem(product_info["name"])
                    name_item.setFlags(name_item.flags() & ~Qt.ItemIsEditable)
                    name_item.setTextAlignment(Qt.AlignCenter)
                    self.tableWidget_2.setItem(row, 1, name_item)

                    # 3. 价格
                    price_item = QTableWidgetItem(f"{product_info['price']:.2f}")
                    price_item.setFlags(price_item.flags() & ~Qt.ItemIsEditable)
                    price_item.setTextAlignment(Qt.AlignCenter)
                    self.tableWidget_2.setItem(row, 2, price_item)

                    # 4. 数量
                    quantity_item = QTableWidgetItem(str(product_info["quantity"]))
                    quantity_item.setFlags(quantity_item.flags() & ~Qt.ItemIsEditable)
                    quantity_item.setTextAlignment(Qt.AlignCenter)
                    self.tableWidget_2.setItem(row, 3, quantity_item)

                    # 5. 商品图片
                    image_label = QLabel()
                    image_label.setAlignment(Qt.AlignCenter)
                    pixmap = QtGui.QPixmap()
                    if pixmap.loadFromData(product_info["image_data"]):
                        scaled_pixmap = pixmap.scaled(80, 80, Qt.KeepAspectRatio, Qt.SmoothTransformation)
                        image_label.setPixmap(scaled_pixmap)
                    else:
                        image_label.setText("图片加载失败")
                    self.tableWidget_2.setCellWidget(row, 4, image_label)
                    self.tableWidget_2.setRowHeight(row, 100)

                    # 6. 创建时间
                    time_item = QTableWidgetItem(product_info["create_time"])
                    time_item.setFlags(time_item.flags() & ~Qt.ItemIsEditable)
                    time_item.setTextAlignment(Qt.AlignCenter)
                    self.tableWidget_2.setItem(row, 5, time_item)

                    # 7. 隐藏列：bin路径
                    path_item = QTableWidgetItem(bin_path)
                    self.tableWidget_2.setItem(row, 6, path_item)

                except Exception as e:
                    print(f"加载商品文件失败：{filename}，错误：{str(e)}")
                    continue

        print("商品数据加载完成，共加载", self.tableWidget_2.rowCount(), "个商品")

    def _add_new_product_to_table(self, product_info, bin_path):
        """将新添加的商品插入到tableWidget_2第一行（实时显示）"""
        row = 0
        self.tableWidget_2.insertRow(row)

        # 1. 商品类别
        category_item = QTableWidgetItem(product_info["category"])
        category_item.setFlags(category_item.flags() & ~Qt.ItemIsEditable)
        category_item.setTextAlignment(Qt.AlignCenter)
        self.tableWidget_2.setItem(row, 0, category_item)

        # 2. 商品名称
        name_item = QTableWidgetItem(product_info["name"])
        name_item.setFlags(name_item.flags() & ~Qt.ItemIsEditable)
        name_item.setTextAlignment(Qt.AlignCenter)
        self.tableWidget_2.setItem(row, 1, name_item)

        # 3. 价格
        price_item = QTableWidgetItem(f"{product_info['price']:.2f}")
        price_item.setFlags(price_item.flags() & ~Qt.ItemIsEditable)
        price_item.setTextAlignment(Qt.AlignCenter)
        self.tableWidget_2.setItem(row, 2, price_item)

        # 4. 数量
        quantity_item = QTableWidgetItem(str(product_info["quantity"]))
        quantity_item.setFlags(quantity_item.flags() & ~Qt.ItemIsEditable)
        quantity_item.setTextAlignment(Qt.AlignCenter)
        self.tableWidget_2.setItem(row, 3, quantity_item)

        # 5. 商品图片
        image_label = QLabel()
        image_label.setAlignment(Qt.AlignCenter)
        pixmap = QtGui.QPixmap()
        if pixmap.loadFromData(product_info["image_data"]):
            scaled_pixmap = pixmap.scaled(80, 80, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            image_label.setPixmap(scaled_pixmap)
        else:
            image_label.setText("图片加载失败")
        self.tableWidget_2.setCellWidget(row, 4, image_label)
        self.tableWidget_2.setRowHeight(row, 100)

        # 6. 创建时间
        time_item = QTableWidgetItem(product_info["create_time"])
        time_item.setFlags(time_item.flags() & ~Qt.ItemIsEditable)
        time_item.setTextAlignment(Qt.AlignCenter)
        self.tableWidget_2.setItem(row, 5, time_item)

        # 7. 隐藏列：bin路径
        path_item = QTableWidgetItem(bin_path)
        self.tableWidget_2.setItem(row, 6, path_item)

        print(f"新商品「{product_info['name']}」已添加到表格")

    def row_tw2_del(self):
        """删除tableWidget_2中选中的商品（同步删除bin文件）"""
        selected_rows = list({item.row() for item in self.tableWidget_2.selectedItems()})
        if not selected_rows:
            QMessageBox.warning(self, "提示", "未选择要删除的商品行！")
            return

        reply = QMessageBox.question(
            self, "确认删除",
            f"是否删除选中的{len(selected_rows)}个商品？\n删除后无法恢复！",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No
        )
        if reply != QMessageBox.Yes:
            return

        delete_count = 0
        for row in sorted(selected_rows, reverse=True):
            path_item = self.tableWidget_2.item(row, 6)
            if not path_item:
                print(f"第{row + 1}行商品无bin路径，直接移除表格行")
                self.tableWidget_2.removeRow(row)
                continue

            bin_path = path_item.text()
            try:
                if os.path.exists(bin_path):
                    os.remove(bin_path)
                    print(f"删除商品文件：{bin_path}")
                self.tableWidget_2.removeRow(row)
                delete_count += 1
            except Exception as e:
                QMessageBox.warning(self, "删除失败", f"第{row + 1}行商品删除失败：{str(e)}")

        QMessageBox.information(self, "删除完成", f"成功删除{delete_count}个商品！")

    def row_tw2_modify(self, Item):
        """修改tableWidget_2中选中的商品字段（同步更新bin文件）"""
        row = Item.row()
        col = Item.column()
        if col not in [0, 1, 2, 3]:
            QMessageBox.warning(self, "提示", "该字段不允许修改！")
            return

        current_value = Item.text().strip()
        path_item = self.tableWidget_2.item(row, 6)
        if not path_item:
            QMessageBox.warning(self, "错误", "未找到商品数据文件，无法修改！")
            return
        bin_path = path_item.text()

        new_value = None
        if col == 0:
            categories = ["零食", "泡面", "生活用品", "饮料"]
            new_value, ok = QInputDialog.getItem(
                self, "修改商品类别", "选择新类别：", categories,
                categories.index(current_value) if current_value in categories else 0,
                False
            )
        elif col == 1:
            new_value, ok = QInputDialog.getText(
                self, "修改商品名称", "输入新名称：", QLineEdit.Normal, current_value
            )
            new_value = new_value.strip()
            if not new_value:
                QMessageBox.warning(self, "错误", "商品名称不能为空！")
                return
        elif col == 2:
            new_value, ok = QInputDialog.getDouble(
                self, "修改商品价格", "输入新价格（元）：", float(current_value),
                0.01, 999999.99, 2
            )
            new_value = round(new_value, 2)
        elif col == 3:
            new_value, ok = QInputDialog.getInt(
                self, "修改商品数量", "输入新数量（件）：", int(current_value),
                1, 9999
            )

        if not ok:
            return

        try:
            with open(bin_path, "rb") as f:
                product_info = pickle.load(f)

            field_map = {0: "category", 1: "name", 2: "price", 3: "quantity"}
            field = field_map[col]
            product_info[field] = new_value

            with open(bin_path, "wb") as f:
                pickle.dump(product_info, f)

            if col == 2:
                Item.setText(f"{new_value:.2f}")
            else:
                Item.setText(str(new_value))

            QMessageBox.information(self, "修改成功", "商品信息已更新！")
        except Exception as e:
            QMessageBox.warning(self, "修改失败", f"保存商品数据出错：{str(e)}")

    def tw2_find_by_name(self):
        """按商品名称模糊查询（输入框触发）"""
        search_name = self.lineEdit_name_3.text().strip().lower()
        row_count = self.tableWidget_2.rowCount()

        for row in range(row_count):
            name_item = self.tableWidget_2.item(row, 1)
            if not name_item:
                self.tableWidget_2.setRowHidden(row, True)
                continue
            if search_name in name_item.text().strip().lower() or not search_name:
                self.tableWidget_2.setRowHidden(row, False)
            else:
                self.tableWidget_2.setRowHidden(row, True)

    def tw2_find_by_category(self):
        """按商品类别精确查询（下拉框触发）"""
        selected_category = self.comboBox_class.currentText().strip()
        print(f"当前选中的类别：{selected_category}")
        row_count = self.tableWidget_2.rowCount()

        for row in range(row_count):
            category_item = self.tableWidget_2.item(row, 0)
            if not category_item:
                self.tableWidget_2.setRowHidden(row, True)
                continue
            if selected_category == "" or selected_category == category_item.text().strip():
                self.tableWidget_2.setRowHidden(row, False)
            else:
                self.tableWidget_2.setRowHidden(row, True)

    # ------------------------------ 2. 核心实例初始化 ------------------------------
    def _init_core_instances(self):
        """初始化人脸检测、识别、数据库操作实例"""
        # 1. 人脸检测器（MTCNN）
        self.face_detector = MTCNN(r"model_data/mtcnn")

        # 2. 人脸识别器（含特征编码器）
        self.face_recognizer = facenet_recognizer.Facenet_recognize()
        self.face_encoding = self.face_recognizer.face_encoding  # 人脸特征编码器

        # 3. 人脸数据库显示实例（管理人脸/考勤表格）
        self.face_data_show = self.face_recognizer.face_data_show
        self.face_data_show.tablewidget(self.tableWidget)  # 人脸信息列表

        # 4. 摄像头初始化
        self.cap = cv2.VideoCapture()
        self.camera_timer = QTimer()  # 摄像头刷新定时器
        self.camera_timer.timeout.connect(self._refresh_camera_display)  # 绑定刷新方法

    # ------------------------------ 3. UI信号槽绑定（核心：绑定搜索按钮） ------------------------------
    def _bind_ui_signals(self):
        """绑定所有按钮、输入框的功能（含购买记录搜索按钮）"""
        # ---------------------- 摄像头控制 ----------------------
        self.button_open.clicked.connect(self.open_detector_camera)   # 打开摄像头（检测模式）
        self.button_close.clicked.connect(self.close_detector_camera) # 关闭摄像头
        self.button_record.clicked.connect(self.taking_pictures)      # 拍照（人脸录入用）

        # ---------------------- 人脸信息管理 ----------------------
        self.pushButton_del.clicked.connect(self.row_tw_del)          # 删除人脸信息行
        self.tableWidget.itemClicked.connect(self.row_tw_modify)      # 修改人脸信息
        # 人脸信息搜索（姓名+班级）
        self.lineEdit_name.setPlaceholderText("enter your name...")
        self.lineEdit_name.textChanged.connect(self.tw_find_with_student_num)
        self.comboBox_id_2.currentIndexChanged.connect(self.tw_find_with_class_num)

        # ---------------------- 购买记录管理（核心：绑定搜索功能） ----------------------
        # 原考勤导出按钮改为购买记录搜索（按用户需求）
        self.pushButton_excel.clicked.connect(self.search_transactions)
        # 搜索框提示文本（已在_init_basic_config中设置）

        # ---------------------- 人脸录入 ----------------------
        self.button_save.clicked.connect(self.dataSave)               # 保存人脸信息（录入）

        # ---------------------- 商品管理 ----------------------
        self.pushButton_add.clicked.connect(self.on_add_product)      # 添加商品
        self.pushButton_del_2.clicked.connect(self.row_tw2_del)       # 删除商品
        self.tableWidget_2.itemClicked.connect(self.row_tw2_modify)   # 修改商品
        self.lineEdit_name_3.setPlaceholderText("输入商品名称查询...")
        self.lineEdit_name_3.textChanged.connect(self.tw2_find_by_name)  # 商品名称查询
        # self.comboBox_class.addItems(["全部"])
        self.comboBox_class.currentIndexChanged.connect(self.tw2_find_by_category)  # 商品类别查询

        # ---------------------- 购买记录刷新 ----------------------
        self.pushButton_update.clicked.connect(self._load_transactions_to_table3)

    def on_add_product(self):
        """点击“添加商品”按钮：弹出弹窗，保存后实时显示到表格"""
        dialog = ProductAddDialog(self)
        if dialog.exec_() != QDialog.Accepted:
            return

        product_info = dialog.product_info
        if not product_info:
            QMessageBox.warning(self, "错误", "未获取到商品信息！")
            return

        if not os.path.exists(self.product_db_dir):
            os.makedirs(self.product_db_dir)

        product_name = product_info["name"].replace("/", "_").replace("\\", "_")
        timestamp = datetime.datetime.now().strftime("%Y%m%d%H%M%S")
        bin_file_name = f"{product_name}_{timestamp}.bin"
        bin_file_path = os.path.join(self.product_db_dir, bin_file_name)

        try:
            with open(bin_file_path, "wb") as f:
                pickle.dump(product_info, f)
            self._add_new_product_to_table(product_info, bin_file_path)
            QMessageBox.information(
                self, "保存成功",
                f"商品「{product_info['name']}」已添加！\n价格：{product_info['price']:.2f}元\n数量：{product_info['quantity']}件"
            )
        except Exception as e:
            QMessageBox.warning(self, "保存失败", f"生成bin文件出错：{str(e)}")
            if os.path.exists(bin_file_path):
                os.remove(bin_file_path)
            return

    # ------------------------------ 4. 临时变量初始化 ------------------------------
    def _init_temp_vars(self):
        """初始化临时存储变量（避免属性不存在报错）"""
        # 摄像头状态
        self.detect_isopen = False  # 摄像头检测模式是否开启
        self.running = False        # 摄像头运行标记
        self.image_show_save = None # 拍照保存的原始图像

        # 人脸录入临时数据
        self.face_feature = None    # 提取的人脸特征
        self.names = []             # 人脸姓名列表
        self.ids = []               # 人脸ID列表
        self.face_info = {}         # 人脸信息字典

        # 表格显示临时数据
        self.faces_info = []        # 识别信息列表（用于textEdit显示）

    # ------------------------------ 5. 摄像头相关方法 ------------------------------
    def open_detector_camera(self):
        """打开摄像头（检测模式，用于人脸拍照）"""
        if not self.detect_isopen:
            if hasattr(self, "recogize_isopen") and self.recogize_isopen and self.cap.isOpened():
                self.close_detector_camera()
                self.recogize_isopen = False

            self.cap = cv2.VideoCapture(0)
            self.running = True
            from threading import Thread
            Thread(target=self._capture_frame_thread, daemon=True).start()
            self.camera_timer.start(50)
            self.detect_isopen = True
            self.button_open.setEnabled(False)
            self.button_close.setEnabled(True)

    def close_detector_camera(self):
        """关闭摄像头，释放资源"""
        self.running = False
        self.camera_timer.stop()
        if self.cap.isOpened():
            self.cap.release()
        self.label_camera.clear()
        self.detect_isopen = False
        self.image_show_save = None
        self.button_open.setEnabled(True)
        self.button_close.setEnabled(False)

    def _capture_frame_thread(self):
        """摄像头帧读取线程（后台运行，避免UI卡顿）"""
        while self.running:
            ret, frame = self.cap.read()
            if ret:
                self.current_frame = cv2.flip(frame, 1)
                self.image_show_save = self.current_frame.copy()
            time.sleep(0.033)  # 控制帧率（≈30FPS）

    def _refresh_camera_display(self):
        """刷新摄像头UI显示（label_camera）"""
        if self.detect_isopen and self.current_frame is not None:
            frame_resized = cv2.resize(self.current_frame, (240, 210), interpolation=cv2.INTER_CUBIC)
            frame_rgb = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB)
            h, w, c = frame_rgb.shape
            q_img = QtGui.QImage(frame_rgb.data, w, h, w * c, QImage.Format_RGB888)
            self.label_camera.setPixmap(QPixmap.fromImage(q_img))

    # ------------------------------ 6. 人脸录入相关方法 ------------------------------
    def taking_pictures(self):
        """拍照：获取当前摄像头帧，检测人脸并显示预览"""
        if not (self.cap.isOpened() and self.detect_isopen):
            self.msg_box.setText("摄像头未打开！请先点击「打开摄像头」")
            self.msg_box.show()
            self.timer.start(2000)
            return

        cv2.imwrite(os.path.join(self.face_feature_dir, "test.jpg"), self.image_show_save)
        img = cv2.imread(os.path.join(self.face_feature_dir, "test.jpg"))

        img_with_box, face_area = self._face_detect_demo(img)
        if len(img_with_box) == 0:
            self.msg_box.setText("未检测到人脸，请调整角度后重试")
            self.msg_box.show()
            self.timer.start(2000)
            return

        self.face_feature = self.face_encoding.encode_reface(face_area)
        cv2.imwrite(os.path.join(self.face_feature_dir, "face.jpg"), img_with_box)
        cv2.imwrite(os.path.join(self.face_feature_dir, "face_feature.jpg"), face_area)

        self._show_face_preview()
        self.msg_box.setText("拍照成功！请填写姓名、学号后点击「保存」")
        self.msg_box.show()
        self.timer.start(2000)

    def _face_detect_demo(self, img):
        """辅助方法：检测人脸并返回带框图像和人脸区域"""
        try:
            boxes = self.face_detector.infer_image(img)
            img_copy = img.copy()
            if boxes is not None and boxes.shape[0] > 0:
                bbox = boxes[0, :4]
                corpbbox = [int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])]
                cv2.rectangle(img_copy, (corpbbox[0], corpbbox[1]), (corpbbox[2], corpbbox[3]), (255, 0, 0), 2)
                face_area = img_copy[corpbbox[1]:corpbbox[3], corpbbox[0]:corpbbox[2]]
                return img_copy, face_area
            return 0, None
        except Exception as e:
            print(f"人脸检测失败：{str(e)}")
            return 0, None

    def _show_face_preview(self):
        """辅助方法：在UI上显示拍照后的人脸预览"""
        pixmap_photo = QPixmap(os.path.join(self.face_feature_dir, "face.jpg"))
        scaled_photo = pixmap_photo.scaled(self.label_photo.size() - QSize(10, 10), Qt.KeepAspectRatio)
        self.label_photo.setPixmap(scaled_photo)

        pixmap_face = QPixmap(os.path.join(self.face_feature_dir, "face_feature.jpg"))
        scaled_face = pixmap_face.scaled(self.label_face.size() - QSize(10, 10), Qt.KeepAspectRatio)
        self.label_face.setPixmap(scaled_face)

        self.label_face.setAlignment(Qt.AlignCenter)
        self.label_photo.setAlignment(Qt.AlignCenter)

    def dataSave(self):
        """保存人脸信息到本地数据库（录入核心逻辑，修复中文路径和文件读取问题）"""
        user_name = self.lineEdit_name_4.text().strip()
        user_id = self.lineEdit_id.text().strip()
        user_cls = self.comboBox_id.currentText().strip()
        user_tele = self.lineEdit_telenum.text().strip()
        if not (user_name and user_id and user_cls and user_tele):
            self.msg_box.setText("信息未填写完整！请填写姓名、标识码、电话号码和身份")
            self.msg_box.show()
            self.timer.start(2000)
            return

        if self.face_feature is None:
            self.msg_box.setText("请先拍照并确保人脸检测成功！")
            self.msg_box.show()
            self.timer.start(2000)
            return

        if not os.path.exists(self.faces_save_dir):
            try:
                os.makedirs(self.faces_save_dir)
            except Exception as e:
                self.msg_box.setText(f"创建人脸保存目录失败：{str(e)}")
                self.msg_box.show()
                self.timer.start(2000)
                return

        photo_src = os.path.abspath(os.path.join(self.face_feature_dir, "face_feature.jpg"))
        safe_user_name = re.sub(r'[\\/*?:"<>|]', "", user_name)
        photo_dst = os.path.abspath(os.path.join(self.faces_save_dir, f"{safe_user_name}.{user_id}.jpg"))

        try:
            if not os.path.exists(photo_src):
                raise FileNotFoundError(f"拍照文件不存在：{photo_src}")
            shutil.copy2(photo_src, photo_dst)
            if not os.path.exists(photo_dst):
                raise Exception(f"文件复制失败，目标路径：{photo_dst}")
        except Exception as e:
            self.msg_box.setText(f"图片保存失败：{str(e)}")
            self.msg_box.show()
            self.timer.start(2000)
            return

        try:
            img_data = np.fromfile(photo_dst, dtype=np.uint8)
            img_np = cv2.imdecode(img_data, cv2.IMREAD_COLOR)
            if img_np is None:
                raise Exception(f"无法读取图片，请检查文件完整性：{photo_dst}")
            img_np = cv2.resize(img_np, (70, 80))
        except Exception as e:
            self.msg_box.setText(f"图片处理失败：{str(e)}")
            self.msg_box.show()
            self.timer.start(2000)
            if os.path.exists(photo_dst):
                os.remove(photo_dst)
            return

        save_result = self.local_save(
            user_id=user_id,
            name=user_name,
            cls=user_cls,
            tele=user_tele,
            feature=pickle.dumps(self.face_feature),
            image=pickle.dumps(img_np)
        )

        if save_result == 1:
            self.msg_box.setText(f"人脸录入成功！\n姓名：{user_name}\n标识码：{user_id}")
            self.face_data_show.tablewidget(self.tableWidget)
            self._reset_input_and_preview()
            self.IsExport = False
        else:
            self.msg_box.setText(f"录入失败：{save_result}")
            if os.path.exists(photo_dst):
                os.remove(photo_dst)

        self.msg_box.show()
        self.timer.start(3000)

    def local_save(self, user_id, name, cls, tele, feature, image):
        """辅助方法：本地序列化保存人脸数据（bin文件）"""
        if user_id in self.face_recognizer.user_ids:
            return "该学号用户已存在！"

        save_path = os.path.join(self.face_db_dir, f"{user_id}.bin")
        try:
            data = {
                "user_id": user_id,
                "name": name,
                "cls": cls,
                'tele': tele,
                "feature": feature,
                "image": image,
                "create_time": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            }
            with open(save_path, "wb") as f:
                pickle.dump(data, f)

            self.face_recognizer.local_database_update()
            self.face_recognizer.face_recognition_counts[name] = 0
            self.face_recognizer.recognition_counts = list(self.face_recognizer.face_recognition_counts.values())
            return 1
        except Exception as e:
            return f"文件保存失败：{str(e)}"

    def _reset_input_and_preview(self):
        """辅助方法：重置输入框和人脸预览"""
        self.lineEdit_name_4.clear()
        self.lineEdit_id.clear()
        self.lineEdit_telenum.clear()
        self.label_face.clear()
        self.label_photo.clear()
        self.face_feature = None

    # ------------------------------ 7. 人脸信息表格管理 ------------------------------
    def tw_find_with_student_num(self):
        """人脸信息表格搜索（按姓名）"""
        self.face_data_show.filter_tw_Data(self.lineEdit_name.text())

    def tw_find_with_class_num(self):
        """人脸信息表格搜索（按班级）"""
        self.face_data_show.filter_tw_Data(self.comboBox_id_2.currentText())

    def row_tw_del(self):
        """删除人脸信息表格选中行"""
        delete_names = self.face_data_show.tablewidget_del()
        if not delete_names:
            self.msg_box.setText("未选择要删除的行！")
            self.msg_box.show()
            self.timer.start(2000)
            return

        for name in delete_names:
            if name in self.face_recognizer.face_recognition_counts:
                self.face_recognizer.face_recognition_counts.pop(name)
        self.face_recognizer.recognition_counts = list(self.face_recognizer.face_recognition_counts.values())

        self.face_recognizer.local_database_update()
        self.IsExport = False
        self.msg_box.setText(f"成功删除 {len(delete_names)} 条人脸信息")
        self.msg_box.show()
        self.timer.start(2000)

    def row_tw_modify(self, Item):
        """修改人脸信息表格选中单元格"""
        row = Item.row()
        col = Item.column()
        original_text = Item.text().strip()
        new_text, ok = QInputDialog.getText(self, "修改信息", f"请输入新内容：", QLineEdit.Normal, original_text)
        if not ok or new_text.strip() == "":
            return

        if col == 0:
            if new_text in self.face_recognizer.user_ids:
                self.msg_box.setText("该学号已存在！无法修改")
                self.msg_box.show()
                self.timer.start(2000)
                return

        if col == 1:
            if original_text in self.face_recognizer.face_recognition_counts:
                self.face_recognizer.face_recognition_counts[new_text] = self.face_recognizer.face_recognition_counts.pop(original_text)
                self.face_recognizer.recognition_counts = list(self.face_recognizer.face_recognition_counts.values())

        new_item = QTableWidgetItem(new_text)
        new_item.setTextAlignment(Qt.AlignCenter)
        self.tableWidget.setItem(row, col, new_item)

        original_user_id = self.tableWidget.item(row, 0).text().strip()
        self.face_data_show.modify_data(col, new_text, original_user_id)
        self.face_recognizer.local_database_update()
        # self.face_data_show.tableview(self.face_data_show.table)
        self.IsExport = False
        self.msg_box.setText("信息修改成功！")
        self.msg_box.show()
        self.timer.start(2000)

    # ------------------------------ 9. 程序退出 ------------------------------
    def Exit(self):
        """退出程序：释放资源+确认提示"""
        reply = QMessageBox.question(self, "退出确认", "是否要退出程序？", QMessageBox.Yes | QMessageBox.No)
        if reply != QMessageBox.Yes:
            return
        if self.detect_isopen:
            self.close_detector_camera()
        # 1. 发送关闭信号给主登录窗口
        self.closed.emit()
        self.close()

    def closeEvent(self, event):
        """窗口关闭事件（点击右上角X时触发）"""
        self.Exit()
        event.accept()


# ------------------------------ 测试入口 ------------------------------
if __name__ == '__main__':
    app = QtWidgets.QApplication(sys.argv)
    app.setFont(QFont("SimHei"))  # 确保中文显示正常
    window = FaceInfoAttendanceRegistration()
    window.show()
    sys.exit(app.exec_())
