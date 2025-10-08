# 🎯 反无人机瞄准辅助系统 (Anti-Drone Aiming Aid System)



![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![YOLO](https://img.shields.io/badge/YOLO-v11-green.svg)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8+-red.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

*基于YOLOv11的智能目标识别与瞄准辅助系统*


## 📋 项目概述

本项目是一个基于深度学习的智能瞄准辅助系统，专为反无人机作战场景设计。系统集成了YOLOv11目标检测模型，能够实时识别摄像头画面中的靶子和人员目标，并提供精确的瞄准辅助功能。

### 🎯 设计目标
- **实时目标检测**: 识别靶子、靶心、环数等射击目标
- **人员识别**: 检测绿色荧光衣等人员目标
- **瞄准辅助**: 提供十字瞄准线和智能瞄准建议
- **校准功能**: 支持手动校准瞄准线偏移
- **用户友好**: 直观的GUI界面，简单易用

## ✨ 主要功能

### 🔍 目标检测功能
- **靶子检测**: 自动识别各种射击靶子
- **靶心定位**: 精确定位靶心位置
- **环数识别**: 识别靶子上的环数标记
- **人员检测**: 识别穿着绿色荧光衣的人员
- **实时标注**: 为检测到的目标绘制边界框和标签

### 🎮 瞄准辅助功能
- **十字瞄准线**: 在屏幕中央显示可调节的十字瞄准线
- **智能瞄准**: 自动推荐最佳瞄准目标
- **距离估算**: 基于目标大小估算距离
- **瞄准建议**: 提供瞄准偏移建议

### ⚙️ 校准与配置
- **手动校准**: 支持用户手动调整瞄准线位置
- **配置保存**: 自动保存用户的校准设置
- **参数调节**: 可调节检测置信度、瞄准线样式等
- **多摄像头支持**: 支持切换不同的摄像头设备

### 🤖 AI模型功能
- **双模型架构**: 通用检测模型 + 专用靶子检测模型
- **自动训练**: 检测到数据集时自动提示训练专用模型
- **模型优化**: 针对靶子检测场景优化的轻量级模型
- **增量学习**: 支持添加新的训练数据持续改进

## 🛠️ 技术栈

### 核心技术
- **深度学习**: YOLOv11 (Ultralytics)
- **计算机视觉**: OpenCV 4.8+
- **编程语言**: Python 3.8+
- **GUI框架**: CustomTkinter (现代化界面)
- **数据处理**: NumPy, Pillow

### 系统要求
- **操作系统**: Windows 10/11, Linux, macOS
- **Python版本**: 3.8 或更高版本
- **内存**: 建议 8GB 以上
- **摄像头**: USB摄像头或内置摄像头
- **GPU**: 可选，支持CUDA加速

## 📁 项目结构

```
ArmyAttack/
├── 📄 README.md                    # 项目说明文档
├── 📄 main.py                      # 主程序入口
├── 📄 requirements.txt             # 依赖包列表
├── 📄 .gitignore                   # Git忽略文件
├── 📁 src/                         # 源代码目录
│   ├── 📄 __init__.py              # 包初始化文件
│   ├── 📄 main_window.py           # 主界面模块
│   ├── 📄 yolo_detector.py         # YOLO检测器
│   ├── 📄 camera_manager.py        # 摄像头管理器
│   └── 📄 crosshair.py             # 瞄准线系统
├── 📁 datasets/                    # 数据集目录
│   └── 📁 targets/                 # 靶子数据集
│       ├── 📄 target.yaml          # 数据集配置
│       ├── 📄 sample_targets.py    # 示例数据生成
│       ├── 📁 images/              # 图片目录
│       └── 📁 labels/              # 标注目录
├── 📁 models/                      # 模型文件目录
│   └── 📁 target_detection/        # 训练好的靶子检测模型
├── 📁 config/                      # 配置文件目录
├── 📁 docs/                        # 文档目录
│   ├── 📄 technical_plan.md        # 技术实现计划
│   ├── 📄 ui_design.md            # 界面设计文档
│   ├── 📄 development_plan.md      # 开发计划
│   └── 📄 execution_plan.md        # 执行计划
├── 📁 tests/                       # 测试文件目录
├── 📄 test_basic.py                # 基础功能测试
├── 📄 test_target_recognition.py   # 靶子识别测试
├── 📄 performance_test.py          # 性能测试
└── 📄 瞄准校准小攻略.md            # 使用攻略
```

## 🚀 快速开始

### 1. 环境准备

```bash
# 克隆项目
git clone https://gitee.com/caredhieacid/anti-drone-aiming-aid.git
cd anti-drone-aiming-aid

# 创建虚拟环境 (推荐)
python -m venv venv

# 激活虚拟环境
# Windows:
venv\Scripts\activate
# Linux/macOS:
source venv/bin/activate
```

### 2. 安装依赖

```bash
# 安装核心依赖
pip install -r requirements.txt

# 使用清华源加速安装 (国内用户推荐)
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

### 3. 运行程序

```bash
# 启动主程序
python main.py
```

### 4. 首次使用

1. **摄像头检测**: 程序启动后会自动检测可用的摄像头设备
2. **模型下载**: 首次运行会自动下载YOLOv11预训练模型
3. **靶子模型训练**: 如果检测到靶子数据集，会询问是否训练专用模型
4. **开始使用**: 点击"开始检测"按钮开始实时目标检测

## 📖 使用指南

### 基本操作

1. **启动摄像头**: 点击"开始检测"按钮或按空格键
2. **停止检测**: 再次点击按钮或按空格键停止
3. **校准瞄准线**: 按C键进入校准模式，点击目标位置进行校准
4. **重置设置**: 按R键重置所有设置到默认值
5. **保存配置**: 程序会自动保存用户的配置设置

### 高级功能

#### 🎯 瞄准线校准
1. 按下 `C` 键进入校准模式
2. 在屏幕上点击实际的瞄准点位置
3. 系统会自动计算并保存偏移量
4. 再次按 `C` 键完成校准

#### 🔧 参数调节
- **置信度阈值**: 在设置面板中调节检测的置信度
- **检测类别**: 选择要检测的目标类型
- **瞄准线样式**: 自定义瞄准线的颜色和样式

#### 🤖 模型训练
```bash
# 运行靶子识别测试和训练
python test_target_recognition.py
```

### 快捷键说明

| 快捷键 | 功能 |
|--------|------|
| `空格键` | 启动/停止摄像头 |
| `C` | 开始/完成瞄准线校准 |
| `R` | 重置所有设置 |
| `S` | 保存当前设置 |
| `Q` | 退出程序 |

## 🧪 测试功能

### 基础功能测试
```bash
python test_basic.py
```

### 靶子识别测试
```bash
python test_target_recognition.py
```

### 性能测试
```bash
python performance_test.py
```

## 📊 性能指标

### 检测性能
- **检测精度**: 靶子检测mAP50 > 95%
- **检测速度**: 实时检测 > 20 FPS
- **响应延迟**: < 100ms
- **内存占用**: < 2GB

### 系统性能
- **启动时间**: < 10秒
- **模型加载**: < 5秒
- **稳定运行**: > 2小时连续运行
- **CPU占用**: < 50% (无GPU加速)

## 🔧 配置说明

### 摄像头配置
```json
{
  "camera": {
    "device_id": 0,
    "width": 640,
    "height": 480,
    "fps": 30
  }
}
```

### YOLO模型配置
```json
{
  "yolo": {
    "model_path": "yolo11n.pt",
    "confidence": 0.5,
    "target_model_path": "models/target_detection.pt"
  }
}
```

### 瞄准线配置
```json
{
  "crosshair": {
    "enabled": true,
    "color": [0, 255, 0],
    "thickness": 2,
    "size": 20,
    "offset_x": 0,
    "offset_y": 0
  }
}
```

## 🐛 故障排除

### 常见问题

#### 1. 摄像头无法打开
- 检查摄像头是否被其他程序占用
- 确认摄像头驱动程序正常
- 尝试更换摄像头设备ID

#### 2. 模型加载失败
- 检查网络连接，确保能下载模型文件
- 手动下载模型文件到指定目录
- 检查磁盘空间是否充足

#### 3. 检测精度不高
- 调整置信度阈值
- 训练专用的靶子检测模型
- 改善光照条件

#### 4. 程序运行缓慢
- 降低摄像头分辨率
- 使用GPU加速
- 关闭不必要的后台程序

### 日志查看
程序运行日志保存在 `logs/tank_yolo.log` 文件中，可以查看详细的错误信息。

## 🤝 贡献指南

欢迎贡献代码和建议！请遵循以下步骤：

1. Fork 本项目
2. 创建特性分支 (`git checkout -b feature/AmazingFeature`)
3. 提交更改 (`git commit -m 'Add some AmazingFeature'`)
4. 推送到分支 (`git push origin feature/AmazingFeature`)
5. 创建 Pull Request


## 👥 开发团队

- **项目负责人**: 小莫同学
- **联系方式**: 1443750230@qq.com
- **技术支持**: 欢迎提交 Issue 或发送邮件

## 🙏 致谢

- [Ultralytics](https://github.com/ultralytics/ultralytics) - YOLOv11 模型
- [OpenCV](https://opencv.org/) - 计算机视觉库
- [CustomTkinter](https://github.com/TomSchimansky/CustomTkinter) - 现代化GUI框架

## 📈 更新日志

### v1.0.0 (2024-01-XX)
- ✅ 基础目标检测功能
- ✅ 瞄准线系统
- ✅ 校准功能
- ✅ 靶子专用检测模型
- ✅ 现代化GUI界面

---

<div align="center">

**🎯 让瞄准更精确，让防御更智能！**

*如果这个项目对你有帮助，请给个 ⭐ Star 支持一下！*

</div>