# -*- coding: utf-8 -*-
# 【已加入客户历史记忆与喜好画像功能】
import json
import os
import pickle
import threading
from collections import Counter
from datetime import datetime

import requests
from PyQt5 import QtCore


class AIChatManager(QtCore.QObject):
    """AI 对话管理类：封装 DeepSeek API 调用及线程处理"""

    response_received = QtCore.pyqtSignal(str)
    loading_changed = QtCore.pyqtSignal(bool)

    def __init__(self, api_key, base_url="https://api.deepseek.com/v1/chat/completions"):
        super().__init__()
        self.api_key = api_key
        self.base_url = base_url
        self.products = []
        self.thread = None
        self._request_seq = 0
        self._active_request_id = 0

        self.current_customer_profile = ""
        self.current_buyer_id = ""
        self.system_prompt = ""
        self.transaction_dir = os.path.join(os.path.dirname(__file__), "product_database", "Transaction")
        self._update_system_prompt()

    def __del__(self):
        self.stop_current_worker()

    def set_products(self, products):
        """设置商品库（从界面获取）"""
        self.products = products if products else self._get_default_products()
        self._update_system_prompt()

    def set_customer_history(self, buyer_id: str):
        """设置当前客户并生成历史画像"""
        self.current_buyer_id = str(buyer_id).strip() if buyer_id is not None else ""
        if self.current_buyer_id:
            self.current_customer_profile = self._generate_history_summary(self.current_buyer_id)
        else:
            self.current_customer_profile = ""
        self._update_system_prompt()

    def _get_default_products(self):
        """默认商品库（当无可用商品时使用）"""
        return [
            {
                "id": 999,
                "name": "默认红烧牛肉面",
                "category": "方便面",
                "price": 4.5,
                "description": "经典红烧牛肉口味方便面，快速充饥",
                "suitable_for": ["早餐", "夜宵", "快速充饥"]
            }
        ]

    def _load_customer_transactions(self, buyer_id):
        """从交易 bin 文件加载指定客户的全部交易记录"""
        records = []
        buyer_id_str = str(buyer_id).strip()
        if not buyer_id_str:
            return records

        if not os.path.isdir(self.transaction_dir):
            return records

        for file_name in os.listdir(self.transaction_dir):
            if not file_name.lower().endswith(".bin"):
                continue

            file_path = os.path.join(self.transaction_dir, file_name)
            try:
                with open(file_path, "rb") as f:
                    data = pickle.load(f)
            except Exception:
                continue

            if not isinstance(data, dict):
                continue

            buyer_info = data.get("buyer_info", {})
            transaction_summary = data.get("transaction_summary", {})
            details = data.get("transaction_details", [])
            if not isinstance(buyer_info, dict):
                continue

            user_id = str(buyer_info.get("user_id", "")).strip()
            if user_id != buyer_id_str:
                continue

            if not isinstance(transaction_summary, dict):
                transaction_summary = {}
            if not isinstance(details, list):
                details = []

            records.append({
                "buyer_info": buyer_info,
                "transaction_summary": transaction_summary,
                "transaction_details": details
            })

        def _parse_buy_time(record):
            buy_time = record.get("transaction_summary", {}).get("buy_time", "")
            if buy_time:
                try:
                    return datetime.strptime(str(buy_time), "%Y-%m-%d %H:%M:%S")
                except Exception:
                    pass
            return datetime.min

        records.sort(key=_parse_buy_time, reverse=True)
        return records

    def _generate_history_summary(self, buyer_id: str) -> str:
        """基于最近 10 笔交易生成客户画像摘要"""
        transactions = self._load_customer_transactions(buyer_id)
        if not transactions:
            return "该客户暂无历史交易记录。请先根据当前需求做通用推荐，并在对话中主动询问口味偏好。"

        recent_transactions = transactions[:10]
        total_orders = len(recent_transactions)

        total_spent = 0.0
        item_counter = Counter()
        category_counter = Counter()
        all_buy_times = []

        for record in recent_transactions:
            summary = record.get("transaction_summary", {})
            details = record.get("transaction_details", [])

            try:
                total_spent += float(summary.get("total_price", 0) or 0)
            except Exception:
                pass

            buy_time = summary.get("buy_time")
            if buy_time:
                try:
                    all_buy_times.append(datetime.strptime(str(buy_time), "%Y-%m-%d %H:%M:%S"))
                except Exception:
                    pass

            for detail in details:
                if not isinstance(detail, dict):
                    continue
                product_name = str(detail.get("product_name", "")).strip()
                product_category = str(detail.get("product_category", "")).strip()
                try:
                    buy_qty = int(detail.get("buy_quantity", 0) or 0)
                except Exception:
                    buy_qty = 0

                if product_name and buy_qty > 0:
                    item_counter[product_name] += buy_qty
                if product_category and buy_qty > 0:
                    category_counter[product_category] += buy_qty

        avg_spent = total_spent / total_orders if total_orders else 0.0

        top_items = item_counter.most_common(3)
        top_categories = category_counter.most_common(3)

        favorite_items_text = "、".join([f"{name}({qty}次)" for name, qty in top_items]) if top_items else "暂无明显偏好"
        favorite_categories_text = "、".join([f"{name}({qty}次)" for name, qty in top_categories]) if top_categories else "暂无明显偏好"

        trend_text = "趋势样本不足"
        if len(recent_transactions) >= 2:
            recent_window = recent_transactions[:3]
            older_window = recent_transactions[3:6]

            recent_sum = 0.0
            for r in recent_window:
                try:
                    recent_sum += float(r.get("transaction_summary", {}).get("total_price", 0) or 0)
                except Exception:
                    pass

            if older_window:
                older_sum = 0.0
                for r in older_window:
                    try:
                        older_sum += float(r.get("transaction_summary", {}).get("total_price", 0) or 0)
                    except Exception:
                        pass

                recent_avg = recent_sum / len(recent_window) if recent_window else 0
                older_avg = older_sum / len(older_window) if older_window else 0

                if recent_avg > older_avg * 1.15:
                    trend_text = "近期客单价有上升趋势"
                elif recent_avg < older_avg * 0.85:
                    trend_text = "近期客单价有下降趋势"
                else:
                    trend_text = "近期消费金额基本稳定"
            else:
                trend_text = "近期有连续复购行为"

        last_buy_time_text = "未知"
        if all_buy_times:
            last_buy_time_text = max(all_buy_times).strftime("%Y-%m-%d %H:%M:%S")

        profile_lines = [
            f"客户ID：{buyer_id}",
            f"历史样本：最近{total_orders}笔交易",
            f"累计消费（最近10笔）：{total_spent:.2f}元，平均客单价：{avg_spent:.2f}元",
            f"最爱商品：{favorite_items_text}",
            f"偏好类别：{favorite_categories_text}",
            f"最近购买时间：{last_buy_time_text}",
            f"最近购买趋势：{trend_text}",
            "推荐策略：优先推荐其高频商品和偏好类别，再给1-2个互补搭配。"
        ]
        return "\n".join(profile_lines)

    def _update_system_prompt(self):
        """重新生成系统提示词（含客户画像）"""
        today = datetime.now().strftime("%Y年%m月%d日")
        current_hour = datetime.now().hour
        time_period = self._get_time_period(current_hour)

        profile_block = self.current_customer_profile.strip()
        if not profile_block:
            profile_block = "当前未识别到客户历史画像。请先做通用推荐，并主动询问偏好。"

        self.system_prompt = f"""你是一个专业的食品饮料推荐顾问。{time_period}今天是{today}。
请严格根据用户需求，从以下【当前可用商品库】中选择最合适的商品进行推荐，不要推荐库外商品！

【当前可用商品库】：
{json.dumps(self.products if self.products else self._get_default_products(), ensure_ascii=False, indent=2)}

【当前客户历史记忆与喜好画像】：
{profile_block}

推荐规则：
1. 必须基于商品库信息推荐，不虚构商品。
2. 先说明推荐理由（为什么匹配用户需求），再列出商品详情（名称、价格、特点）。
3. 支持商品搭配推荐（如“方便面+饮料”）。
4. 语言友好自然，分点清晰，避免冗长。
5. 若用户需求不明确，先询问澄清问题。"""

    def send_query(self, user_query):
        """发送用户查询（启动线程处理）"""
        if not user_query.strip():
            self.response_received.emit("❌ 请输入有效的查询内容")
            return

        self._update_system_prompt()
        self.stop_current_worker()
        self.loading_changed.emit(True)

        self._request_seq += 1
        self._active_request_id = self._request_seq
        request_id = self._active_request_id

        self.thread = AIWorker(
            api_key=self.api_key,
            base_url=self.base_url,
            products=self.products,
            query=user_query,
            request_id=request_id,
            system_prompt=self.system_prompt
        )
        self.thread.result_ready.connect(self._on_result_ready)
        self.thread.finished.connect(self.thread.deleteLater)
        self.thread.start()

    def stop_current_worker(self):
        """安全停止当前 worker 线程（窗口关闭或新查询覆盖时调用）"""
        if not self.thread:
            return
        if self.thread.isRunning():
            self.thread.cancel()
            self.thread.wait(200)
        self.thread = None

    def _on_result_ready(self, request_id, result):
        """接收线程返回结果并转发"""
        if request_id != self._active_request_id:
            return
        self.loading_changed.emit(False)
        self.response_received.emit(result)
        self.thread = None

    def _get_time_period(self, hour):
        if 6 <= hour < 10:
            return "现在是早餐时间，"
        if 11 <= hour < 14:
            return "现在是午餐时间，"
        if 17 <= hour < 20:
            return "现在是晚餐时间，"
        if 21 <= hour < 24 or 0 <= hour < 6:
            return "现在是夜宵时间，"
        return ""


class AIWorker(QtCore.QThread):
    """AI 处理工作线程：实际执行 API 调用"""

    result_ready = QtCore.pyqtSignal(int, str)

    def __init__(self, api_key, base_url, products, query, request_id, system_prompt):
        super().__init__()
        self.api_key = api_key
        self.base_url = base_url
        self.products = products
        self.query = query
        self.request_id = request_id
        self.system_prompt = system_prompt
        self._cancel_event = threading.Event()

    def cancel(self):
        self._cancel_event.set()

    def run(self):
        try:
            if self._cancel_event.is_set():
                return
            result = self._call_deepseek_api()
            if self._cancel_event.is_set():
                return
            self.result_ready.emit(self.request_id, result)
        except Exception as e:
            if not self._cancel_event.is_set():
                self.result_ready.emit(self.request_id, f"❌ 处理失败：{str(e)}")

    def _call_deepseek_api(self):
        if not self.api_key or self.api_key == "your_deepseek_api_key_here":
            return "❌ 错误：请先设置有效的 DeepSeek API 密钥"

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}"
        }

        data = {
            "model": "deepseek-chat",
            "messages": [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": self.query}
            ],
            "temperature": 0.7,
            "max_tokens": 1000
        }

        try:
            response = requests.post(
                self.base_url,
                headers=headers,
                json=data,
                timeout=(5, 20)
            )

            if response.status_code == 401:
                return "❌ 错误：API 密钥验证失败，请检查密钥是否正确"
            if response.status_code == 402:
                return "❌ 错误：API 账户余额不足，请充值后使用"
            if response.status_code == 404:
                return "❌ 错误：API 端点不存在，请检查 URL 是否正确"
            if response.status_code >= 500:
                return f"❌ 错误：服务器错误（状态码 {response.status_code}），请稍后重试"

            response.raise_for_status()
            resp_data = response.json()
            choices = resp_data.get("choices", [])
            if not choices:
                return "❌ 错误：API 返回为空，未获取到推荐结果"
            message = choices[0].get("message", {})
            content = message.get("content")
            if not content:
                return "❌ 错误：API 返回格式异常，缺少 content"
            return content

        except requests.exceptions.ConnectionError:
            return "❌ 错误：无法连接到 API 服务，请检查网络"
        except requests.exceptions.Timeout:
            return "❌ 错误：API 请求超时，请稍后重试"
        except Exception as e:
            return f"❌ 未知错误：{str(e)}"
