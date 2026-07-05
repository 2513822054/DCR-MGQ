import torch
import torch.nn as nn
import torch.nn.functional as F
import copy
import json
import os
import sys
from typing import Dict, Any, Tuple, List
import torch.ao.quantization
from tqdm import tqdm
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.join(current_dir, '..')
if project_root not in sys.path:
    sys.path.append(project_root)
os.chdir(project_root) # ⬅️ 将当前工作目录更改为 DCR
from datasets.CIFAR100 import get_model,utils
from methods.QuantizationPipeline import QuantizationPipeline

def evaluate_model(
    model: nn.Module, 
    loader: torch.utils.data.DataLoader, 
    criterion: nn.Module, 
    device: torch.device
) -> Tuple[float, float]:
    """
    在指定数据集上评估模型的损失和准确率。
    """
    model.eval()
    model.to(device)
    
    total_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for data, labels in tqdm(loader, desc="Evaluating"):
            images, labels = data.to(device), labels.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            total_loss += loss.item() * images.size(0)
            
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
    avg_loss = total_loss / total
    accuracy = 100 * correct / total
    
    return avg_loss, accuracy

# ==============================================================================
# 6. 主执行流程 (Main)
# ==============================================================================

if __name__ == "__main__":
    
    print("\n--- [1/5] 正在初始化设置 ---")
    
    # --- 1. 设置 ---
    # device = "cuda:7" if torch.cuda.is_available() else "cpu"
    # device = torch.device(device_str)
    # 注意：你的代码在顶部写死了 "cuda:7"，我们遵循这个设定
    device_str = "cuda:6"
    if not torch.cuda.is_available():
        print(f"警告: CUDA 不可用，将使用 CPU。")
        device_str = "cpu"
    elif torch.cuda.device_count() <= 7 and device_str == "cuda:6":
         print(f"警告: 你指定了 {device_str}，但 torch.cuda.device_count() 是 {torch.cuda.device_count()}。将使用 cuda:0。")
         device_str = "cuda:0"
         
    device = torch.device(device_str)
    print(f"将使用设备: {device}")
    
    config_path = "/media/h3c/users/huanghepeng/DCR/models/CIFAR100/vgg13/config_w4A4.json"
    batch_size = 256
    
    # --- 2. 加载模型、数据和配置 ---
    print("\n--- [2/5] 正在加载模型、数据和配置 ---")
    
    try:
        model = get_model.get_model("vgg13")
        print("  > 原始模型 (vgg13) 加载成功。")
    except Exception as e:
        print(f"  > 错误: 加载模型失败。 {e}")
        sys.exit(1)
        
    try:
        # 你使用测试集作为校准集
        test_loader = utils.get_test_dataloader(batch_size=batch_size)
        print(f"  > 测试/校准数据加载器 (Batch Size: {batch_size}) 加载成功。")
        print(f"  > 数据集大小: {len(test_loader.dataset)} (约 {len(test_loader)} 批)")
    except Exception as e:
        print(f"  > 错误: 加载数据失败。 {e}")
        sys.exit(1)

    try:
        with open(config_path, 'r') as f:
            quant_config = json.load(f)
        print(f"  > 量化配置文件 '{config_path}' 加载成功。")
    except FileNotFoundError:
        print(f"  > 错误: 找不到配置文件 '{config_path}'。")
        print(f"  > 请确保你已经运行了 generate_config 脚本。")
        sys.exit(1)

    criterion = nn.CrossEntropyLoss()

    # --- 3. 评估原始模型 ---
    print("\n--- [3/5] 正在评估原始模型 (FP32) ---")
    
    # 评估前，模型需要移到设备上
    model.to(device)
    orig_loss, orig_acc = evaluate_model(model, test_loader, criterion, device)
    print(f"  > 原始模型 (FP32) - 损失: {orig_loss:.4f}, 准确率: {orig_acc:.2f}%")

    # --- 4. 运行量化流程 ---
    print("\n--- [4/5] 正在运行伪量化 (PTQ) 流程 ---")
    
    # 量化 Pipeline 在 CPU 上运行，将模型移回 CPU
    model.cpu() 
    
    pipeline = QuantizationPipeline(model=model, config=quant_config)
    quantized_model = pipeline.run(calib_loader=test_loader)
    
    print("\n  > 伪量化模型结构 (部分):")
    # 打印一个示例，看 QReLU 是否被替换
    try:
        print(f"    quantized_model.conv1: {quantized_model.conv1}")
        print(f"    quantized_model.conv2_x[0].residual_function[2]: {quantized_model.conv2_x[0].residual_function[2]}")
    except Exception as e:
        print(f"    (无法打印示例结构: {e})")

    # --- 5. 评估量化模型 ---
    print("\n--- [5/5] 正在评估伪量化模型 (Quantized) ---")
    
    # 评估前，将量化模型移到设备上
    quantized_model.to(device)
    quant_loss, quant_acc = evaluate_model(quantized_model, test_loader, criterion, device)
    print(f"  > 量化模型 (PTQ) - 损失: {quant_loss:.4f}, 准确率: {quant_acc:.2f}%")

    # --- 最终总结 ---
    print("\n" + "="*50)
    print(" 📊 最终评估结果总结")
    print("="*50)
    print(f"| {'模型':<16} | {'损失 (Loss)':<12} | {'准确率 (Acc)':<12} |")
    print(f"|{'-'*18}|{'-'*14}|{'-'*14}|")
    print(f"| 原始模型 (FP32) | {orig_loss:<12.4f} | {orig_acc:<12.2f}% |")
    print(f"| 量化模型 (PTQ) | {quant_loss:<12.4f} | {quant_acc:<12.2f}% |")
    print(f"| 准确率下降 (Δ)  | {' ':<12} | {(orig_acc - quant_acc):<12.2f}% |")
    print("="*50)