from tests._chapter_utils import read_source


def test_ch04_product_add_dialog_validation_exists():
    src = read_source("sys_admin_logic.py")
    assert "class ProductAddDialog" in src
    assert "def _save_product_info" in src
    assert "QDoubleValidator" in src
    assert "QIntValidator" in src
    assert "请填写完整商品信息并选择图片" in src or "璇峰～鍐欏畬鏁村晢鍝佷俊鎭苟閫夋嫨鍥剧墖" in src


def test_ch04_transaction_loading_and_search_exists():
    src = read_source("sys_admin_logic.py")
    assert "def _load_transactions_to_table3" in src
    assert 'required_keys = ["buyer_info", "transaction_summary", "transaction_details"]' in src
    assert "def show_transaction_details" in src
    assert "def search_transactions" in src

