from datetime import datetime

from conftest import write_transaction_bin


def test_load_customer_transactions_filters_and_sorts(manager, seed_transactions):
    rows = manager._load_customer_transactions("u001")
    assert len(rows) == 10
    assert rows[0]["buyer_info"]["user_id"] == "u001"
    assert rows[0]["transaction_summary"]["buy_time"] >= rows[-1]["transaction_summary"]["buy_time"]


def test_load_customer_transactions_ignores_bad_files(manager, temp_transaction_dir):
    with open(temp_transaction_dir / "bad.bin", "wb") as f:
        f.write(b"not-a-pickle")
    with open(temp_transaction_dir / "bad2.bin", "wb") as f:
        f.write(b"")
    rows = manager._load_customer_transactions("u001")
    assert rows == []


def test_generate_history_summary_empty_history(manager):
    text = manager._generate_history_summary("nobody")
    assert "暂无历史交易记录" in text


def test_generate_history_summary_contains_profile_fields(manager, temp_transaction_dir):
    now = datetime(2026, 4, 12, 20, 0, 0)
    for i in range(6):
        write_transaction_bin(
            temp_transaction_dir / f"x{i}.bin",
            buyer_id="vip001",
            buy_time=now.replace(day=max(1, 12 - i)),
            total_price=20 + i * 2,
            details=[
                {"product_name": "可乐", "product_category": "饮料", "buy_quantity": 2},
                {"product_name": "红烧牛肉面", "product_category": "方便面", "buy_quantity": 1},
            ],
        )
    text = manager._generate_history_summary("vip001")
    assert "客户ID：vip001" in text
    assert "最爱商品" in text
    assert "偏好类别" in text
    assert "累计消费" in text
    assert "最近购买趋势" in text


def test_set_customer_history_updates_prompt(manager, temp_transaction_dir):
    write_transaction_bin(
        temp_transaction_dir / "single.bin",
        buyer_id="u100",
        buy_time=datetime(2026, 4, 12, 10, 0, 0),
        total_price=12.5,
        details=[{"product_name": "可乐", "product_category": "饮料", "buy_quantity": 1}],
    )
    manager.set_customer_history("u100")
    assert manager.current_buyer_id == "u100"
    assert "客户ID：u100" in manager.current_customer_profile
    assert "当前客户历史记忆与喜好画像" in manager.system_prompt
    assert "客户ID：u100" in manager.system_prompt
