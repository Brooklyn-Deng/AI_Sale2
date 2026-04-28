import os
import pickle
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def write_transaction_bin(path, buyer_id, buy_time, total_price, details, user_name="测试用户", user_type="普通用户"):
    data = {
        "buyer_info": {
            "user_id": str(buyer_id),
            "user_name": user_name,
            "user_type": user_type,
        },
        "transaction_summary": {
            "transaction_id": f"TR_{buyer_id}_{buy_time.strftime('%Y%m%d%H%M%S')}",
            "buy_time": buy_time.strftime("%Y-%m-%d %H:%M:%S"),
            "total_products": len(details),
            "total_price": total_price,
        },
        "transaction_details": details,
    }
    with open(path, "wb") as f:
        pickle.dump(data, f)


@pytest.fixture
def temp_transaction_dir(tmp_path):
    tdir = tmp_path / "Transaction"
    tdir.mkdir(parents=True, exist_ok=True)
    return tdir


@pytest.fixture
def manager(temp_transaction_dir):
    from ai_chat_manager import AIChatManager

    m = AIChatManager(api_key="test-key")
    m.transaction_dir = str(temp_transaction_dir)
    m.set_products(
        [
            {"id": 1, "name": "可乐", "category": "饮料", "price": 3.5, "description": "汽水", "suitable_for": ["夜宵"]},
            {"id": 2, "name": "红烧牛肉面", "category": "方便面", "price": 5.0, "description": "泡面", "suitable_for": ["夜宵"]},
        ]
    )
    return m


@pytest.fixture
def seed_transactions(temp_transaction_dir):
    now = datetime(2026, 4, 12, 12, 0, 0)
    for i in range(12):
        buyer = "u001" if i < 10 else "u002"
        details = [
            {"product_name": "可乐", "product_category": "饮料", "buy_quantity": 1 + (i % 2)},
            {"product_name": "红烧牛肉面", "product_category": "方便面", "buy_quantity": 1},
        ]
        write_transaction_bin(
            temp_transaction_dir / f"tx_{i}.bin",
            buyer_id=buyer,
            buy_time=now - timedelta(days=i),
            total_price=10 + i,
            details=details,
        )
    return temp_transaction_dir
