"""
pytest 公共配置文件。

这个文件不会写具体测试用例，只负责给整个 tests 目录提供公共测试环境。

当前作用：
1. 把项目根目录加入 sys.path。
2. 让测试文件可以直接 import 根目录下的业务模块，例如：
   - ai_chat_manager.py
   - main.py
   - face_database.py
   - sys_normal_logic.py

为什么需要它：
pytest 从 tests 目录收集测试时，Python 有时只把 tests 目录放进导入路径，
导致业务模块报 ModuleNotFoundError。这里统一修复路径，比每个测试文件重复写更清晰。
"""

import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent

# 只在路径不存在时加入，避免重复插入。
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
