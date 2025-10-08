#!/usr/bin/env python3
"""
靶子识别功能测试脚本
用于测试YOLO靶子检测模型的功能
"""

import sys
import os
import cv2
import numpy as np
from pathlib import Path

# 添加src目录到Python路径
current_dir = Path(__file__).parent
src_dir = current_dir / "src"
sys.path.insert(0, str(src_dir))

from yolo_detector import YOLODetector

def test_target_detection():
    """测试靶子检测功能"""
    print("=" * 60)
    print("🎯 靶子识别功能测试")
    print("=" * 60)
    
    # 初始化YOLO检测器
    print("1. 初始化YOLO检测器...")
    detector = YOLODetector(confidence=0.3)  # 降低置信度以便测试
    
    if not detector.initialize():
        print("❌ YOLO检测器初始化失败")
        return False
    
    print("✅ YOLO检测器初始化成功")
    
    # 检查靶子数据集
    print("\n2. 检查靶子数据集...")
    dataset_yaml = "datasets/targets/target.yaml"
    train_images_dir = "datasets/targets/images/train"
    
    if not os.path.exists(dataset_yaml):
        print("❌ 靶子数据集配置文件不存在")
        return False
    
    if not os.path.exists(train_images_dir):
        print("❌ 训练图片目录不存在")
        return False
    
    train_images = [f for f in os.listdir(train_images_dir) if f.endswith(('.jpg', '.png', '.jpeg'))]
    print(f"✅ 找到 {len(train_images)} 张训练图片")
    
    # 测试靶子检测模型是否存在
    print("\n3. 检查靶子检测模型...")
    target_model_path = "models/target_detection.pt"
    
    if os.path.exists(target_model_path):
        print("✅ 发现已训练的靶子检测模型")
        detector.load_target_model(target_model_path)
    else:
        print("⚠️  未找到专用靶子检测模型")
        
        # 询问是否要训练模型
        response = input("是否要训练靶子检测模型？(y/n): ").lower().strip()
        if response == 'y':
            print("开始训练靶子检测模型...")
            success = detector.train_target_model(
                dataset_yaml=dataset_yaml,
                epochs=20,  # 快速训练
                imgsz=640
            )
            
            if success:
                print("✅ 靶子检测模型训练完成")
            else:
                print("❌ 靶子检测模型训练失败")
                return False
        else:
            print("跳过模型训练，将使用通用模型")
    
    # 测试图片检测
    print("\n4. 测试图片检测...")
    
    if train_images:
        # 选择第一张图片进行测试
        test_image_path = os.path.join(train_images_dir, train_images[0])
        print(f"测试图片: {test_image_path}")
        
        # 读取图片
        image = cv2.imread(test_image_path)
        if image is None:
            print("❌ 无法读取测试图片")
            return False
        
        print(f"图片尺寸: {image.shape}")
        
        # 执行检测
        print("执行靶子检测...")
        target_detections = detector.detect_targets(image)
        general_detections = detector.detect(image)
        
        print(f"靶子检测结果: {len(target_detections)} 个目标")
        print(f"通用检测结果: {len(general_detections)} 个目标")
        
        # 显示检测结果
        if target_detections:
            print("\n靶子检测详情:")
            for i, detection in enumerate(target_detections):
                print(f"  目标 {i+1}:")
                print(f"    类别: {detection['class_name']}")
                print(f"    置信度: {detection['confidence']:.3f}")
                print(f"    边界框: {detection['bbox']}")
                print(f"    中心点: {detection['center']}")
        
        # 绘制检测结果并保存
        result_image = image.copy()
        if target_detections:
            result_image = detector.draw_detections(result_image, target_detections)
        
        # 保存结果图片
        result_path = "test_result.jpg"
        cv2.imwrite(result_path, result_image)
        print(f"✅ 检测结果已保存到: {result_path}")
        
        # 显示图片（如果可能）
        try:
            cv2.imshow("Target Detection Test", result_image)
            print("按任意键关闭图片窗口...")
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        except:
            print("无法显示图片窗口（可能是无头环境）")
    
    print("\n5. 测试摄像头检测...")
    
    # 测试摄像头检测（可选）
    response = input("是否要测试摄像头实时检测？(y/n): ").lower().strip()
    if response == 'y':
        test_camera_detection(detector)
    
    print("\n" + "=" * 60)
    print("🎯 靶子识别功能测试完成")
    print("=" * 60)
    
    return True

def test_camera_detection(detector):
    """测试摄像头实时检测"""
    print("启动摄像头实时检测测试...")
    print("按 'q' 键退出，按 's' 键保存当前帧")
    
    # 打开摄像头
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ 无法打开摄像头")
        return
    
    frame_count = 0
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("❌ 无法读取摄像头帧")
                break
            
            frame_count += 1
            
            # 每5帧执行一次检测（提高性能）
            if frame_count % 5 == 0:
                # 执行靶子检测
                target_detections = detector.detect_targets(frame)
                
                # 绘制检测结果
                if target_detections:
                    frame = detector.draw_detections(frame, target_detections)
                    
                    # 显示检测信息
                    info_text = f"Targets: {len(target_detections)}"
                    cv2.putText(frame, info_text, (10, 30), 
                               cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            # 显示帧
            cv2.imshow("Camera Target Detection Test", frame)
            
            # 处理按键
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                # 保存当前帧
                save_path = f"camera_test_frame_{frame_count}.jpg"
                cv2.imwrite(save_path, frame)
                print(f"帧已保存到: {save_path}")
    
    except KeyboardInterrupt:
        print("\n用户中断测试")
    
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("摄像头测试结束")

def main():
    """主函数"""
    try:
        success = test_target_detection()
        if success:
            print("✅ 所有测试通过")
        else:
            print("❌ 测试失败")
            sys.exit(1)
    
    except KeyboardInterrupt:
        print("\n测试被用户中断")
    except Exception as e:
        print(f"❌ 测试过程中出现错误: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()