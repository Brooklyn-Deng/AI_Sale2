# 【已加入客户历史记忆与喜好画像功能】
import sys
import os
import pickle
import time
from datetime import datetime

import torch
from PyQt5 import QtCore, QtGui, QtWidgets
from PyQt5.Qt import *
from PyQt5.QtWidgets import (QDialog, QGridLayout, QComboBox, QLineEdit,
                             QPushButton, QLabel, QFileDialog, QMessageBox,
                             QAbstractItemView, QHeaderView, QHBoxLayout)

from ui_py.sys_normal import Ui_MainWindow_normal

from io import BytesIO
from PIL import Image, ImageDraw, ImageFont
from ai_chat_manager import AIChatManager

from ultralytics import YOLO
import numpy as np
import cv2


class NormalMainWindow(QtWidgets.QMainWindow, Ui_MainWindow_normal):
    closed = QtCore.pyqtSignal()

    def __init__(self, user_dict=None, parent=None):
        super().__init__(parent)
        self.setupUi(self)
        self.setWindowTitle('智能零售系统')
        self._init_ai_chat()
        self._init_product_management()
        self._load_product_to_table3()

        self.name_dicts = {'chips': '薯片', 'oreo': '奥利奥', 'iced_tea': '冰红茶', 'moli_tea': '茉莉茶', 'tissue': '抽纸',
                           'Toothpaste': '云南白药', 'noodle': '全家福（泡面）', 'Shampoo': '海飞丝'}

        if user_dict is None:
            self.user_dict = {'cls': '用户', 'user_id': '004', 'name': '张三'}
        else:
            self.user_dict = user_dict

        self._on_face_recognized(self.user_dict)

        try:
            self.model = YOLO(
                os.path.join(os.path.dirname(__file__), "model_data", "best.pt"))
            print('加载识别模型成功')
        except Exception as e:
            print('加载模型失败', e)

        if hasattr(self, 'model'):
            self.model(torch.Tensor(1, 3, 640, 640))

        self.pushButton_del_2.clicked.connect(self.detect_with_yolo)
        self.pushButton_del.clicked.connect(self._success_transaction)

    def _success_transaction(self):
        pixmap = self.label_rec.pixmap()
        if pixmap is None or pixmap.isNull():
            QMessageBox.warning(self, "提示", "没有可检测的图片，请先完成商品购买以生成汇总图。")
            return

        update_failed_products = []
        for detail in self.transaction_details:
            bin_path = detail["original_bin_path"]
            remaining_qty = detail["remaining_stock"]
            product_name = detail["product_name"]

            try:
                with open(bin_path, "rb") as f:
                    product_info = pickle.load(f)
                product_info["quantity"] = remaining_qty
                with open(bin_path, "wb") as f:
                    pickle.dump(product_info, f)

                for row in range(self.tableWidget_3.rowCount()):
                    if self.tableWidget_3.item(row, 6).text().strip() == bin_path:
                        self.tableWidget_3.item(row, 3).setText(str(remaining_qty))
                        self.buy_qty_labels[row].setText("0")
                        break
            except Exception as e:
                update_failed_products.append(f"【{product_name}】（错误：{str(e)}）")

        if update_failed_products:
            success_msg = f"\n----------------------\n注意：以下商品库存更新失败（需手动核对）：\n" + "\n".join(
                update_failed_products)
            QMessageBox.warning(self, "警告", success_msg)
        else:
            self.label_rec.clear()
            self.textEdit_2.clear()
            QMessageBox.information(self, "提示", "交易成功！")

    def detect_with_yolo(self):
        pixmap = self.label_rec.pixmap()
        if pixmap is None or pixmap.isNull():
            QMessageBox.warning(self, "提示", "没有可检测的图片，请先完成商品购买以生成汇总图。")
            return

        pil_image = self._pixmap_to_pil(pixmap)

        try:
            results = self.model(pil_image)
        except Exception as e:
            QMessageBox.critical(self, "检测失败", f"目标检测过程出错：{str(e)}")
            return

        annotated_image = results[0].plot()
        detection_info = self._get_detection_info(results[0], self.transaction_details)

        annotated_pixmap = self._numpy_to_pixmap(annotated_image)
        self.label_rec.setPixmap(annotated_pixmap)

        self.textEdit_2.clear()
        self.textEdit_2.append("### YOLO目标检测结果 ###\n")
        self.textEdit_2.append(detection_info)

    def _pixmap_to_pil(self, pixmap):
        image = pixmap.toImage()
        if image.format() != QtGui.QImage.Format_RGB888:
            image = image.convertToFormat(QtGui.QImage.Format_RGB888)
        width, height = image.width(), image.height()
        buffer = image.bits()
        buffer.setsize(height * width * 3)
        return Image.frombytes("RGB", (width, height), buffer.asstring())

    def _numpy_to_pixmap(self, numpy_array):
        rgb_array = cv2.cvtColor(numpy_array, cv2.COLOR_BGR2RGB)
        height, width, channel = rgb_array.shape
        bytes_per_line = channel * width
        q_image = QtGui.QImage(
            rgb_array.data, width, height, bytes_per_line,
            QtGui.QImage.Format_RGB888
        )
        return QtGui.QPixmap.fromImage(q_image)

    def _get_detection_info(self, result, transaction_details):
        info = ""
        total_price = 0.0
        detected_items = {}

        if len(result.boxes) == 0:
            return "未检测到任何目标。"

        for i, box in enumerate(result.boxes):
            cls_id = int(box.cls[0])
            class_name = result.names[cls_id]
            detected_items[class_name] = detected_items.get(class_name, 0) + 1

        for product_name, detect_count in detected_items.items():
            for detail in transaction_details:
                if detail["product_name"] == self.name_dicts.get(product_name, product_name):
                    price = detail["product_price"]
                    subtotal = price * detect_count
                    total_price += subtotal
                    info += f"{self.name_dicts.get(product_name, product_name)} {detect_count}×{price} = {subtotal:.2f}（元）\n"
                    break

        info += f"\n总价格：{total_price:.2f}元"
        return info

    def _init_ai_chat(self):
        api_key = os.getenv("DEEPSEEK_API_KEY", "your_deepseek_api_key_here")
        self.ai_manager = AIChatManager(api_key=api_key)
        self.ai_manager.response_received.connect(self._handle_ai_response)
        self.ai_manager.loading_changed.connect(self._handle_loading_status)

        self.textEdit.setReadOnly(True)
        self.textEdit.setLineWrapMode(QtWidgets.QTextEdit.WidgetWidth)
        self.textEdit.setPlaceholderText("欢迎询问商品推荐，输入需求后点击‘发送’...")
        self.lineEdit.setPlaceholderText("请输入你的需求（例如“推荐晚餐”或“搭配饮料的零食”）...")

        self.pushButton.clicked.connect(self.send_chat_message)

    def _on_face_recognized(self, recognized_user_info):
        buyer_id = ""
        if isinstance(recognized_user_info, dict):
            buyer_id = str(recognized_user_info.get("user_id", "")).strip()
        try:
            self.ai_manager.set_customer_history(buyer_id)
        except Exception as e:
            print(f"客户历史画像加载失败：{str(e)}")

    def keyPressEvent(self, event):
        if event.key() in [Qt.Key_Return, Qt.Key_Enter]:
            if self.lineEdit.text().strip():
                self.send_chat_message()
                event.accept()
            else:
                event.ignore()
        else:
            super().keyPressEvent(event)

    def send_chat_message(self):
        user_input = self.lineEdit.text().strip()
        if not user_input:
            QMessageBox.warning(self, "提示", "请输入你的需求后再发送！")
            return

        self.lineEdit.clear()

        current_time = datetime.now().strftime("%H:%M:%S")
        user_msg = f"【你 {current_time}】\n{user_input}\n\n"
        self.textEdit.append(user_msg)
        self.textEdit.setTextColor(QtGui.QColor(0, 102, 204))

        self.ai_manager.send_query(user_input)

    def _handle_ai_response(self, response):
        current_time = datetime.now().strftime("%H:%M:%S")
        ai_msg = f"【AI {current_time}】\n{response}\n\n"
        self.textEdit.append(ai_msg)
        self.textEdit.setTextColor(QtGui.QColor(0, 153, 0))
        self.textEdit.moveCursor(QtGui.QTextCursor.End)

    def _handle_loading_status(self, is_loading):
        if is_loading:
            self.textEdit.append("【AI 思考中...】\n请稍候...\n\n")
            self.textEdit.setTextColor(QtGui.QColor(153, 153, 153))
            self.pushButton.setEnabled(False)
        else:
            self.pushButton.setEnabled(True)

    def _synthesize_product_images(self, transaction_details):
        valid_images = []
        for detail in transaction_details:
            img_data = detail.get("product_image_data")
            buy_qty = detail.get("buy_quantity", 0)
            product_name = detail.get("product_name", "未知商品")

            if not img_data or buy_qty <= 0:
                continue

            try:
                base_img = Image.open(BytesIO(img_data)).convert("RGB")
                for _ in range(buy_qty):
                    valid_images.append(base_img.copy())
                print(f"已添加【{product_name}】图片 × {buy_qty}")
            except Exception as e:
                print(f"解码商品【{product_name}】图片失败：{str(e)}")
                continue

        if not valid_images:
            blank_img = Image.new("RGB", (800, 600), color=(245, 245, 245))
            draw = ImageDraw.Draw(blank_img)
            try:
                font = ImageFont.truetype("simhei.ttf", 30)
            except:
                font = ImageFont.load_default()
            text = "无商品图片可展示"
            text_bbox = draw.textbbox((0, 0), text, font=font)
            text_width = text_bbox[2] - text_bbox[0]
            text_height = text_bbox[3] - text_bbox[1]
            text_x = (800 - text_width) // 2
            text_y = (600 - text_height) // 2
            draw.text((text_x, text_y), text, font=font, fill=(100, 100, 100))
            valid_images.append(blank_img)

        total_img_count = len(valid_images)
        max_cols = 6
        cols = min(total_img_count, max_cols)
        rows = (total_img_count + cols - 1) // cols
        if rows > 5:
            rows = 5
            cols = (total_img_count + rows - 1) // rows

        total_width, total_height = 800, 600
        padding = 15
        gap = 10
        available_width = total_width - 2 * padding - (cols - 1) * gap
        available_height = total_height - 2 * padding - (rows - 1) * gap - 30
        img_area_width = available_width // cols
        img_area_height = available_height // rows

        composite_img = Image.new("RGB", (total_width, total_height), color=(255, 255, 255))

        for idx, img in enumerate(valid_images):
            row_idx = idx // cols
            col_idx = idx % cols
            x = padding + col_idx * (img_area_width + gap)
            y = padding + row_idx * (img_area_height + gap) + 30

            img_width, img_height = img.size
            scale = min(img_area_width / img_width, img_area_height / img_height)
            new_img_width = int(img_width * scale)
            new_img_height = int(img_height * scale)
            resized_img = img.resize((new_img_width, new_img_height), Image.Resampling.LANCZOS)

            center_x = x + (img_area_width - new_img_width) // 2
            center_y = y + (img_area_height - new_img_height) // 2
            composite_img.paste(resized_img, (center_x, center_y))

        draw = ImageDraw.Draw(composite_img)
        try:
            title_font = ImageFont.truetype("simhei.ttf", 22)
        except:
            title_font = ImageFont.load_default()
        total_item_count = sum([detail.get("buy_quantity", 0) for detail in transaction_details])
        title = f"购买商品汇总（共{total_item_count}件）"
        title_bbox = draw.textbbox((0, 0), title, font=title_font)
        title_width = title_bbox[2] - title_bbox[0]
        title_x = (total_width - title_width) // 2
        title_y = 10
        draw.text((title_x, title_y), title, font=title_font, fill=(0, 102, 204))

        buffer = BytesIO()
        composite_img.save(buffer, format="JPEG", quality=92)
        buffer.seek(0)
        pixmap = QtGui.QPixmap()
        pixmap.loadFromData(buffer.getvalue())
        return pixmap

    def _init_product_management(self):
        self.product_db_dir = "product_database"
        self.transaction_dir = os.path.join(self.product_db_dir, "Transaction")
        for dir_path in [self.product_db_dir, self.transaction_dir]:
            if not os.path.exists(dir_path):
                os.makedirs(dir_path)

        self.tableWidget_3.setColumnCount(7)
        self.tableWidget_3.setHorizontalHeaderLabels([
            "商品类别", "商品名称", "价格（元）", "库存数量（件）",
            "商品图片", "购买操作", "bin文件路径"
        ])
        self.tableWidget_3.setColumnHidden(6, True)
        self.tableWidget_3.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.tableWidget_3.setColumnWidth(4, 120)
        self.tableWidget_3.setRowHeight(0, 100)
        self.tableWidget_3.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.tableWidget_3.setEditTriggers(QAbstractItemView.NoEditTriggers)

        self.buy_qty_labels = []

        self.lineEdit_name_2.textChanged.connect(self.tw3_find_by_name)
        self.comboBox_class_2.addItems(["全部", "零食", "泡面", "生活用品", "饮料"])
        self.comboBox_class_2.currentIndexChanged.connect(self.tw3_find_by_category)
        self.pushButton_excel.clicked.connect(self.save_transaction)

        self.msg_box = QMessageBox(self)
        self.msg_box.setWindowTitle("提示")

    def _create_buy_widget(self, row):
        buy_widget = QWidget()
        buy_layout = QHBoxLayout(buy_widget)
        buy_layout.setContentsMargins(0, 0, 0, 0)

        minus_btn = QPushButton("-")
        minus_btn.setFixedSize(30, 30)
        minus_btn.clicked.connect(lambda _, r=row: self.buy_minus(r))

        buy_qty_label = QLabel("0")
        buy_qty_label.setAlignment(Qt.AlignCenter)
        buy_qty_label.setFixedWidth(40)

        plus_btn = QPushButton("+")
        plus_btn.setFixedSize(30, 30)
        plus_btn.clicked.connect(lambda _, r=row: self.buy_plus(r))

        buy_layout.addWidget(minus_btn)
        buy_layout.addWidget(buy_qty_label)
        buy_layout.addWidget(plus_btn)

        return buy_widget, buy_qty_label

    def buy_plus(self, row):
        stock_item = self.tableWidget_3.item(row, 3)
        if not stock_item:
            QMessageBox.warning(self, "提示", "未获取到库存信息！")
            return
        stock_qty = int(stock_item.text().strip())
        current_buy_qty = int(self.buy_qty_labels[row].text().strip())

        if current_buy_qty + 1 <= stock_qty:
            self.buy_qty_labels[row].setText(str(current_buy_qty + 1))
        else:
            QMessageBox.warning(self, "提示", f"购买数量不能超过库存（当前库存：{stock_qty}件）！")

    def buy_minus(self, row):
        current_buy_qty = int(self.buy_qty_labels[row].text().strip())
        if current_buy_qty - 1 >= 0:
            self.buy_qty_labels[row].setText(str(current_buy_qty - 1))
        else:
            QMessageBox.warning(self, "提示", "购买数量不能小于0！")

    def save_transaction(self):
        self.transaction_details = []
        total_price = 0.0

        row_count = self.tableWidget_3.rowCount()
        for row in range(row_count):
            buy_qty = int(self.buy_qty_labels[row].text().strip())
            if buy_qty <= 0:
                continue

            category = self.tableWidget_3.item(row, 0).text().strip()
            name = self.tableWidget_3.item(row, 1).text().strip()
            price = float(self.tableWidget_3.item(row, 2).text().strip())
            stock_qty = int(self.tableWidget_3.item(row, 3).text().strip())
            bin_path = self.tableWidget_3.item(row, 6).text().strip()

            if buy_qty > stock_qty:
                QMessageBox.warning(
                    self, "错误",
                    f"【{name}】购买数量（{buy_qty}件）超过库存（{stock_qty}件），该商品将跳过！"
                )
                continue

            item_subtotal = price * buy_qty
            total_price = round(total_price + item_subtotal, 2)

            try:
                with open(bin_path, "rb") as f:
                    product_info = pickle.load(f)
                image_data = product_info["image_data"]
                product_create_time = product_info["create_time"]
            except Exception as e:
                QMessageBox.warning(self, "错误", f"读取【{name}】数据失败：{str(e)}，该商品将跳过！")
                continue

            remaining_qty = stock_qty - buy_qty

            self.transaction_details.append({
                "product_category": category,
                "product_name": name,
                "product_price": price,
                "buy_quantity": buy_qty,
                "original_stock": stock_qty,
                "remaining_stock": remaining_qty,
                "item_subtotal": item_subtotal,
                "product_create_time": product_create_time,
                "product_image_data": image_data,
                "original_bin_path": bin_path
            })

        if not self.transaction_details:
            QMessageBox.information(self, "提示", "未检测到需要购买的商品（请先通过‘+’选择购买数量）！")
            self.label_rec.clear()
            return

        buy_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        transaction_id = f"TR_{self.user_dict.get('user_id', 'unknown')}_{datetime.now().strftime('%Y%m%d%H%M%S%f')}"

        complete_transaction = {
            "buyer_info": {
                "user_id": self.user_dict.get("user_id", "未知ID"),
                "user_name": self.user_dict.get("name", "未知姓名"),
                "user_type": self.user_dict.get("cls", "普通用户")
            },
            "transaction_summary": {
                "transaction_id": transaction_id,
                "buy_time": buy_time,
                "total_products": len(self.transaction_details),
                "total_price": total_price
            },
            "transaction_details": self.transaction_details
        }

        self.transaction_bin_name = f"{transaction_id}.bin"
        self.transaction_bin_path = os.path.join(self.transaction_dir, self.transaction_bin_name)

        try:
            with open(self.transaction_bin_path, "wb") as f:
                pickle.dump(complete_transaction, f)
        except Exception as e:
            QMessageBox.critical(self, "严重错误", f"交易记录保存失败：{str(e)}，所有购买操作将取消！")
            return

        try:
            synthesized_pixmap = self._synthesize_product_images(self.transaction_details)
            self.label_rec.setPixmap(synthesized_pixmap)
        except Exception as e:
            QMessageBox.warning(self, "图片合成提示", f"商品图片合成失败：{str(e)}，将不显示汇总图")
            self.label_rec.clear()

        success_msg = f"""
        添加购物车成功！
        ----------------------
        购买者信息：
        • 用户名：{self.user_dict.get('name', '未知姓名')}
        • 用户ID：{self.user_dict.get('user_id', '未知ID')}
        ----------------------
        交易总信息：
        • 交易ID：{transaction_id}
        • 购买时间：{buy_time}
        • 购买商品种类：{len(self.transaction_details)} 种
        • 交易总价格：{total_price:.2f} 元
        • 商品图片已显示在右侧预览区！
        """
        QMessageBox.information(self, "提示", success_msg)

    def _load_product_to_table3(self):
        self.tableWidget_3.setRowCount(0)
        self.buy_qty_labels.clear()
        self.local_products = []

        for filename in os.listdir(self.product_db_dir):
            if filename.endswith(".bin") and "transaction" not in filename:
                bin_path = os.path.join(self.product_db_dir, filename)
                try:
                    with open(bin_path, "rb") as f:
                        product = pickle.load(f)
                    required_fields = ["category", "name", "price", "quantity", "image_data"]
                    if not all(field in product for field in required_fields):
                        print(f"跳过无效文件：{filename}（缺少字段）")
                        continue

                    row = self.tableWidget_3.rowCount()
                    self.tableWidget_3.insertRow(row)
                    self.tableWidget_3.setRowHeight(row, 100)

                    item_cat = QTableWidgetItem(product["category"])
                    item_cat.setFlags(item_cat.flags() & ~Qt.ItemIsEditable)
                    item_cat.setTextAlignment(Qt.AlignCenter)
                    self.tableWidget_3.setItem(row, 0, item_cat)

                    item_name = QTableWidgetItem(product["name"])
                    item_name.setFlags(item_name.flags() & ~Qt.ItemIsEditable)
                    item_name.setTextAlignment(Qt.AlignCenter)
                    self.tableWidget_3.setItem(row, 1, item_name)

                    item_price = QTableWidgetItem(f"{product['price']:.2f}")
                    item_price.setFlags(item_price.flags() & ~Qt.ItemIsEditable)
                    item_price.setTextAlignment(Qt.AlignCenter)
                    self.tableWidget_3.setItem(row, 2, item_price)

                    item_stock = QTableWidgetItem(str(product["quantity"]))
                    item_stock.setFlags(item_stock.flags() & ~Qt.ItemIsEditable)
                    item_stock.setTextAlignment(Qt.AlignCenter)
                    self.tableWidget_3.setItem(row, 3, item_stock)

                    label_img = QLabel()
                    label_img.setAlignment(Qt.AlignCenter)
                    pixmap = QtGui.QPixmap()
                    if pixmap.loadFromData(product["image_data"]):
                        scaled_pix = pixmap.scaled(80, 80, Qt.KeepAspectRatio, Qt.SmoothTransformation)
                        label_img.setPixmap(scaled_pix)
                    else:
                        label_img.setText("图片加载失败")
                    self.tableWidget_3.setCellWidget(row, 4, label_img)

                    buy_widget, buy_qty_label = self._create_buy_widget(row)
                    self.tableWidget_3.setCellWidget(row, 5, buy_widget)
                    self.buy_qty_labels.append(buy_qty_label)

                    item_path = QTableWidgetItem(bin_path)
                    self.tableWidget_3.setItem(row, 6, item_path)

                    self.local_products.append({
                        "id": len(self.local_products) + 1,
                        "name": product["name"],
                        "category": product["category"],
                        "price": product["price"],
                        "description": product.get("description", f"经典{product['category']}"),
                        "suitable_for": product.get("suitable_for", [product["category"]])
                    })

                except Exception as e:
                    print(f"加载商品失败：{filename}，错误：{str(e)}")
                    continue

        print(f"商品加载完成，共 {self.tableWidget_3.rowCount()} 个商品")
        self.ai_manager.set_products(self.local_products)
        print(f"商品加载完成，共 {self.tableWidget_3.rowCount()} 个商品（已同步到AI）")

    def _add_product_to_table3(self, product, bin_path):
        row = 0
        self.tableWidget_3.insertRow(row)
        self.tableWidget_3.setRowHeight(row, 100)

        item_cat = QTableWidgetItem(product["category"])
        item_cat.setFlags(item_cat.flags() & ~Qt.ItemIsEditable)
        item_cat.setTextAlignment(Qt.AlignCenter)
        self.tableWidget_3.setItem(row, 0, item_cat)

        item_name = QTableWidgetItem(product["name"])
        item_name.setFlags(item_name.flags() & ~Qt.ItemIsEditable)
        item_name.setTextAlignment(Qt.AlignCenter)
        self.tableWidget_3.setItem(row, 1, item_name)

        item_price = QTableWidgetItem(f"{product['price']:.2f}")
        item_price.setFlags(item_price.flags() & ~Qt.ItemIsEditable)
        item_price.setTextAlignment(Qt.AlignCenter)
        self.tableWidget_3.setItem(row, 2, item_price)

        item_stock = QTableWidgetItem(str(product["quantity"]))
        item_stock.setFlags(item_stock.flags() & ~Qt.ItemIsEditable)
        item_stock.setTextAlignment(Qt.AlignCenter)
        self.tableWidget_3.setItem(row, 3, item_stock)

        label_img = QLabel()
        label_img.setAlignment(Qt.AlignCenter)
        pixmap = QtGui.QPixmap()
        if pixmap.loadFromData(product["image_data"]):
            scaled_pix = pixmap.scaled(80, 80, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            label_img.setPixmap(scaled_pix)
        else:
            label_img.setText("图片加载失败")
        self.tableWidget_3.setCellWidget(row, 4, label_img)

        buy_widget, buy_qty_label = self._create_buy_widget(row)
        self.tableWidget_3.setCellWidget(row, 5, buy_widget)
        self.buy_qty_labels.insert(row, buy_qty_label)

        item_path = QTableWidgetItem(bin_path)
        self.tableWidget_3.setItem(row, 6, item_path)

    def tw3_find_by_name(self):
        keyword = self.lineEdit_name_2.text().strip().lower()
        for row in range(self.tableWidget_3.rowCount()):
            name_item = self.tableWidget_3.item(row, 1)
            if not name_item:
                self.tableWidget_3.setRowHidden(row, True)
                continue
            if keyword in name_item.text().strip().lower() or not keyword:
                self.tableWidget_3.setRowHidden(row, False)
            else:
                self.tableWidget_3.setRowHidden(row, True)

    def tw3_find_by_category(self):
        selected_cat = self.comboBox_class_2.currentText().strip()
        for row in range(self.tableWidget_3.rowCount()):
            cat_item = self.tableWidget_3.item(row, 0)
            if not cat_item:
                self.tableWidget_3.setRowHidden(row, True)
                continue
            if selected_cat == "全部" or selected_cat == cat_item.text().strip():
                self.tableWidget_3.setRowHidden(row, False)
            else:
                self.tableWidget_3.setRowHidden(row, True)

    def row_tw3_del(self):
        selected_rows = list({item.row() for item in self.tableWidget_3.selectedItems()})
        if not selected_rows:
            QMessageBox.warning(self, "提示", "未选择要删除的商品！")
            return

        reply = QMessageBox.question(
            self, "确认删除", f"是否删除选中的 {len(selected_rows)} 个商品？",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No
        )
        if reply != QMessageBox.Yes:
            return

        delete_count = 0
        for row in sorted(selected_rows, reverse=True):
            bin_path = self.tableWidget_3.item(row, 6).text().strip()
            try:
                if os.path.exists(bin_path):
                    os.remove(bin_path)
                self.tableWidget_3.removeRow(row)
                del self.buy_qty_labels[row]
                delete_count += 1
            except Exception as e:
                QMessageBox.warning(self, "删除失败", f"第{row + 1}行删除出错：{str(e)}")

        QMessageBox.information(self, "完成", f"成功删除{delete_count}个商品！")

    def row_tw3_modify(self, item):
        row = item.row()
        col = item.column()
        if col not in [0, 1, 2, 3]:
            QMessageBox.warning(self, "提示", "该字段不允许修改！")
            return

        current_val = item.text().strip()
        bin_path = self.tableWidget_3.item(row, 6).text().strip()
        new_val = None

        if col == 0:
            categories = ["零食", "泡面", "生活用品", "饮料"]
            new_val, ok = QInputDialog.getItem(
                self, "修改类别", "选择新类别：", categories,
                categories.index(current_val) if current_val in categories else 0, False
            )
        elif col == 1:
            new_val, ok = QInputDialog.getText(self, "修改名称", "输入新名称：", QLineEdit.Normal, current_val)
            new_val = new_val.strip()
            if not new_val:
                QMessageBox.warning(self, "错误", "名称不能为空！")
                return
        elif col == 2:
            new_val, ok = QInputDialog.getDouble(
                self, "修改价格", "输入新价格（元）：", float(current_val), 0.01, 999999.99, 2
            )
            new_val = round(new_val, 2)
        elif col == 3:
            new_val, ok = QInputDialog.getInt(
                self, "修改库存", "输入新库存（件）：", int(current_val), 0, 9999
            )

        if not ok:
            return

        try:
            with open(bin_path, "rb") as f:
                product = pickle.load(f)
            field_map = {0: "category", 1: "name", 2: "price", 3: "quantity"}
            product[field_map[col]] = new_val
            with open(bin_path, "wb") as f:
                pickle.dump(product, f)

            if col == 2:
                item.setText(f"{new_val:.2f}")
            else:
                item.setText(str(new_val))

            if col == 3:
                new_stock = new_val
                current_buy_qty = int(self.buy_qty_labels[row].text().strip())
                if current_buy_qty > new_stock:
                    self.buy_qty_labels[row].setText(str(new_stock))
                    QMessageBox.warning(self, "提示", f"购买数量已自动调整为新库存（{new_stock}件）！")

            QMessageBox.information(self, "成功", "商品信息已更新！")
        except Exception as e:
            QMessageBox.warning(self, "失败", f"保存修改出错：{str(e)}")

    def closeEvent(self, event):
        reply = QMessageBox.question(
            self, "退出确认", "是否要退出系统？",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No
        )
        if reply == QMessageBox.Yes:
            event.accept()
            self.closed.emit()
            self.close()
        else:
            event.ignore()


if __name__ == '__main__':
    app = QtWidgets.QApplication(sys.argv)
    app.setFont(QFont("SimHei", 14))
    window = NormalMainWindow()
    window.show()
    QMessageBox.information(window, "提示", "欢迎您，%s" % window.user_dict['name'])
    sys.exit(app.exec_())
