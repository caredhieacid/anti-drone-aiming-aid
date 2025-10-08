# 小坦克YOLO目标识别系统
# 源代码包初始化文件

__version__ = "1.0.0"
__author__ = "Tank Vision Team"
__description__ = "小坦克YOLO目标识别系统"

# 导出主要模块
from .camera import CameraManager
from .detector import YOLODetector
from .crosshair import Crosshair
from .ui import MainWindow

__all__ = [
    'CameraManager',
    'YOLODetector', 
    'Crosshair',
    'MainWindow'
]