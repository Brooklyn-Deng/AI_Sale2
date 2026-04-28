from datetime import datetime, timedelta

from conftest import write_transaction_bin


def test_ch09_history_summary_stability_under_many_records(manager, temp_transaction_dir):
    now = datetime(2026, 4, 12, 12, 0, 0)
    for i in range(200):
        write_transaction_bin(
            temp_transaction_dir / f"bulk_{i}.bin",
            buyer_id="stress001",
            buy_time=now - timedelta(minutes=i),
            total_price=10 + (i % 7),
            details=[{"product_name": "可乐", "product_category": "饮料", "buy_quantity": 1}],
        )

    text = manager._generate_history_summary("stress001")
    assert "客户ID：stress001" in text
    assert "最近10笔交易" in text

