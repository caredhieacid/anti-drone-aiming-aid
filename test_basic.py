#!/usr/bin/env python3
"""
基础功能测试脚本
测试摄像头、YOLO检测和瞄准线的基本功能
"""

import sys
import os
from pathlib import Path

# 添加src目录到Python路径
current_dir = Path(__file__).parent
src_dir = current_dir / "src"
sys.path.insert(0, str(src_dir))

import cv2
import numpy as np
import time
import logging

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def test_camera():
    """测试摄像头功能"""
    print("=" * 50)
    print("🎥 测试摄像头功能")
    print("=" * 50)
    
    try:
        from camera_manager import CameraManager
        
        # 创建摄像头管理器
        camera = CameraManager(camera_id=0, width=640, height=480)
        
        # 初始化摄像头
        if not camera.initialize():
            print("❌ 摄像头初始化失败")
            return False
        
        print("✅ 摄像头初始化成功")
        
        # 获取摄像头信息
        info = camera.get_camera_info()
        print(f"📊 摄像头信息: {info}")
        
        # 测试单帧捕获
        ret, frame = camera.cap.read()
        if ret:
            print(f"✅ 成功捕获帧: {frame.shape}")
        else:
            print("❌ 帧捕获失败")
            return False
        
        # 释放资源
        camera.release()
        print("✅ 摄像头测试完成")
        return True
        
    except Exception as e:
        print(f"❌ 摄像头测试失败: {e}")
        return False

def test_yolo():
    """测试YOLO检测功能"""
    print("\n" + "=" * 50)
    print("🎯 测试YOLO检测功能")
    print("=" * 50)
    
    try:
        from yolo_detector import YOLODetector
        
        # 创建YOLO检测器
        detector = YOLODetector(model_path="yolo11n.pt", confidence=0.5)
        
        # 初始化模型
        if not detector.initialize():
            print("❌ YOLO模型初始化失败")
            return False
        
        print("✅ YOLO模型初始化成功")
        
        # 获取模型信息
        info = detector.get_model_info()
        print(f"📊 模型信息: 类别数量 = {len(info.get('classes', {}))}")
        
        # 创建测试图像
        test_image = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.rectangle(test_image, (100, 100), (200, 200), (255, 255, 255), -1)
        
        # 执行检测
        detections = detector.detect(test_image)
        print(f"✅ 检测完成，发现 {len(detections)} 个目标")
        
        # 测试绘制功能
        result_image = detector.draw_detections(test_image, detections)
        print(f"✅ 绘制功能测试完成: {result_image.shape}")
        
        print("✅ YOLO检测测试完成")
        return True
        
    except Exception as e:
        print(f"❌ YOLO检测测试失败: {e}")
        return False

def test_crosshair():
    """测试瞄准线功能"""
    print("\n" + "=" * 50)
    print("🎯 测试瞄准线功能")
    print("=" * 50)
    
    try:
        from crosshair import Crosshair
        
        # 创建瞄准线
        crosshair = Crosshair(frame_width=640, frame_height=480)
        
        print("✅ 瞄准线初始化成功")
        
        # 测试不同样式
        styles = ["cross", "dot", "circle"]
        test_image = np.zeros((480, 640, 3), dtype=np.uint8)
        
        for style in styles:
            crosshair.set_style(style)
            result_image = crosshair.draw(test_image.copy())
            print(f"✅ {style} 样式绘制成功: {result_image.shape}")
        
        # 测试位置设置
        crosshair.set_position(320, 240)  # 中心位置
        center = crosshair.get_center_position()
        print(f"✅ 位置设置成功: {center}")
        
        # 测试偏移设置
        crosshair.set_offset(10, -5)
        center = crosshair.get_center_position()
        print(f"✅ 偏移设置成功: {center}")
        
        # 测试校准功能
        crosshair.start_calibration()
        crosshair.add_calibration_point(100, 100)
        crosshair.add_calibration_point(200, 200)
        crosshair.add_calibration_point(150, 150)
        crosshair.finish_calibration()
        print("✅ 校准功能测试完成")
        
        print("✅ 瞄准线测试完成")
        return True
        
    except Exception as e:
        print(f"❌ 瞄准线测试失败: {e}")
        return False

def test_integration():
    """集成测试"""
    print("\n" + "=" * 50)
    print("🔧 集成测试")
    print("=" * 50)
    
    try:
        from camera_manager import CameraManager
        from yolo_detector import YOLODetector
        from crosshair import Crosshair
        
        # 初始化所有组件
        camera = CameraManager(camera_id=0, width=640, height=480)
        detector = YOLODetector(model_path="yolo11n.pt", confidence=0.5)
        crosshair = Crosshair(frame_width=640, frame_height=480)
        
        # 初始化
        if not camera.initialize():
            print("❌ 摄像头初始化失败")
            return False
        
        if not detector.initialize():
            print("❌ YOLO初始化失败")
            return False
        
        print("✅ 所有组件初始化成功")
        
        # 捕获一帧进行处理
        ret, frame = camera.cap.read()
        if not ret:
            print("❌ 无法捕获帧")
            return False
        
        # YOLO检测
        detections = detector.detect(frame)
        processed_frame = detector.draw_detections(frame, detections)
        
        # 添加瞄准线
        final_frame = crosshair.draw(processed_frame)
        
        print(f"✅ 集成处理完成: 检测到 {len(detections)} 个目标")
        print(f"✅ 最终图像尺寸: {final_frame.shape}")
        
        # 释放资源
        camera.release()
        
        print("✅ 集成测试完成")
        return True
        
    except Exception as e:
        print(f"❌ 集成测试失败: {e}")
        return False

def main():
    """主测试函数"""
    print("🚀 开始基础功能测试")
    print("测试时间:", time.strftime("%Y-%m-%d %H:%M:%S"))
    
    results = []
    
    # 执行各项测试
    results.append(("摄像头", test_camera()))
    results.append(("YOLO检测", test_yolo()))
    results.append(("瞄准线", test_crosshair()))
    results.append(("集成测试", test_integration()))
    
    # 输出测试结果
    print("\n" + "=" * 50)
    print("📊 测试结果汇总")
    print("=" * 50)
    
    passed = 0
    total = len(results)
    
    for test_name, result in results:
        status = "✅ 通过" if result else "❌ 失败"
        print(f"{test_name:12} : {status}")
        if result:
            passed += 1
    
    print("-" * 50)
    print(f"总计: {passed}/{total} 项测试通过")
    
    if passed == total:
        print("🎉 所有测试通过！系统运行正常")
        return True
    else:
        print("⚠️  部分测试失败，请检查相关功能")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)