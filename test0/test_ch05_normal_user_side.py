from tests._chapter_utils import read_source


def test_ch05_buy_quantity_guard_exists():
    src = read_source("sys_normal_logic.py")
    assert "def buy_plus" in src
    assert "def buy_minus" in src
    assert "不能超过库存" in src or "涓嶈兘瓒呰繃搴撳瓨" in src
    assert "不能小于0" in src or "涓嶈兘灏忎簬0" in src


def test_ch05_transaction_file_schema_exists():
    src = read_source("sys_normal_logic.py")
    assert "def save_transaction" in src
    assert "transaction_id = f\"TR_" in src
    assert '"buyer_info"' in src
    assert '"transaction_summary"' in src
    assert '"transaction_details"' in src
    assert "total_price" in src

