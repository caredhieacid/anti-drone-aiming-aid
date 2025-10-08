# 测试模块初始化文件
# 小坦克YOLO目标识别系统测试套件

import sys
import os

# 添加源代码路径到Python路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

# 测试配置
TEST_CONFIG = {
    'test_data_dir': 'test_data',
    'mock_camera': True,
    'test_model_path': 'models/test_model.pt',
    'timeout': 30  # 测试超时时间(秒)
}

__all__ = ['TEST_CONFIG']