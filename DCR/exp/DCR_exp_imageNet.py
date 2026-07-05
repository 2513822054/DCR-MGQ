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
from datasets.CIFAR100 import utils
from datasets.CIFAR100.get_model import get_model as get_model_CIFAR100
from methods.QuantizationPipeline import QuantizationPipeline
from methods import QuantizeModels
from datasets.imageNet import getdata as imgNet_getdata
import torchvision.models as models
from datasets.imageNet.get_model import get_model as get_model_imageNet
from datasets.imageNet import getdata as getdata_imageNet
import torchvision
# ==============================================================================
# 4. 为了方便量化 我们将torchvision的BasicBlock模块变成Sequential形式的
# ==============================================================================
class SequentialBasicBlock(nn.Module):
    expansion: int = 1

    def __init__(self, original_block: torchvision.models.resnet.BasicBlock):
        super().__init__()

        # 1. 主路径 (Residual Function)
        # 原始 BasicBlock 的结构是: conv1 -> bn1 -> relu (共享) -> conv2 -> bn2
        self.residual_function = nn.Sequential(
            original_block.conv1,
            original_block.bn1,
            nn.ReLU(inplace=True), # 为第一个 conv-bn 对添加独立的 ReLU 实例
            original_block.conv2,
            original_block.bn2,
        )
        
        # 2. 快捷连接 (Shortcut)
        self.shortcut = original_block.downsample if original_block.downsample else nn.Sequential()
        
        # 3. 最后的 ReLU 激活 (放在顶层)
        self.relu = nn.ReLU(inplace=True)
        
        # 4. 存储原模块的 forward 逻辑
        self.original_forward = original_block.forward

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 重用原始 BasicBlock 的逻辑
        identity = x
        out = self.residual_function(x)
        
        # 如果 downsample 存在，则应用它
        if self.shortcut is not None and len(self.shortcut) > 0:
            identity = self.shortcut(x)
            
        out += identity
        return self.relu(out)

# ==============================================================================
# 4. 为了方便量化 我们将torchvision的Bottleneck模块变成Sequential形式的
# ==============================================================================
class SequentialBottleneck(nn.Module):
    expansion: int = 4

    def __init__(self, original_block: torchvision.models.resnet.Bottleneck):
        super().__init__()
        
        # 1. 主路径 (Residual Function)
        # 原始 Bottleneck 的结构是: conv1 -> bn1 -> relu (共享) -> conv2 -> bn2 -> relu (共享) -> conv3 -> bn3
        self.residual_function = nn.Sequential(
            original_block.conv1,
            original_block.bn1,
            nn.ReLU(inplace=True), # 为第一个 conv-bn 对添加独立的 ReLU 实例
            original_block.conv2,
            original_block.bn2,
            nn.ReLU(inplace=True), # 为第二个 conv-bn 对添加独立的 ReLU 实例
            original_block.conv3,
            original_block.bn3,
        )
        
        # 2. 快捷连接 (Shortcut)
        # 原始 downsample 属性 (如果存在) 是一个 nn.Sequential(Conv, BN)
        self.shortcut = original_block.downsample if original_block.downsample else nn.Sequential()
        
        # 3. 最后的 ReLU 激活 (放在顶层)
        # 原始 relu 实例是共享的，我们将它复制一份作为 Bottleneck 的最终输出激活
        self.relu = nn.ReLU(inplace=True) 
        
        # 4. 存储原模块的 forward 逻辑
        # 确保 forward 行为与原 Bottleneck 保持一致
        self.original_forward = original_block.forward

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 重用原始 Bottleneck 的逻辑：Residual_func + Shortcut, 然后是最后的 ReLU
        identity = x
        out = self.residual_function(x)
        
        # 如果 downsample 存在，则应用它
        if self.shortcut is not None and len(self.shortcut) > 0:
            identity = self.shortcut(x)
            
        out += identity
        return self.relu(out)
    
# ==============================================================================
# 2. 模型转换函数
# ==============================================================================

def _set_module(model: nn.Module, name: str, new_module: nn.Module):
    """辅助函数：按名称 (e.g., 'layer1.0') 替换子模块。"""
    parts = name.split('.')
    parent = model
    for part in parts[:-1]:
        # 逐层深入
        if part.isdigit():
            parent = parent[int(part)]
        else:
            parent = getattr(parent, part)
    # 设置最后一层
    if parts[-1].isdigit():
        parent[int(parts[-1])] = new_module
    else:
        setattr(parent, parts[-1], new_module)
# ==============================================================================
# 4. 为了方便量化 我们将torchvision的BasicBlock和BottleNeck模块变成Sequential形式的
# ==============================================================================
def replace_resnet_blocks_with_sequential(model: nn.Module) -> nn.Module:
    """
    递归遍历 ResNet 模型，将 torchvision.models.resnet.Bottleneck 和 BasicBlock 
    实例替换为包含 nn.Sequential 结构的自定义版本 (SequentialBottleneck/SequentialBasicBlock)。
    
    Args:
        model (nn.Module): 待转换的 ResNet 模型。
        
    Returns:
        nn.Module: 转换后的模型。
    """
    
    print("🚀 开始将 ResNet Block 转换为 Sequential 结构...")
    
    # 存储要替换的模块名称和新模块
    replacements = {}
    
    def find_blocks(module: nn.Module, current_prefix: str):
        for name, child in module.named_children():
            current_full_name = f"{current_prefix}.{name}" if current_prefix else name
            
            if isinstance(child, torchvision.models.resnet.Bottleneck):
                # 找到 Bottleneck，创建 SequentialBottleneck 并记录替换
                print(f"  - 找到并标记 Bottleneck 替换: {current_full_name}")
                new_block = SequentialBottleneck(child)
                replacements[current_full_name] = new_block
                
                # 由于 SequentialBottleneck 内部结构是固定的，我们不需要递归进去
                
            elif isinstance(child, torchvision.models.resnet.BasicBlock):
                # 找到 BasicBlock，创建 SequentialBasicBlock 并记录替换
                print(f"  - 找到并标记 BasicBlock 替换: {current_full_name}")
                new_block = SequentialBasicBlock(child)
                replacements[current_full_name] = new_block
                
                # 同样，不需要递归进入
                
            elif len(list(child.named_children())) > 0:
                # 如果不是目标 Block 且有子模块，则递归继续深入
                find_blocks(child, current_full_name)

    # 1. 递归查找所有目标 Block
    find_blocks(model, "")
    
    # 2. 执行替换
    for name, new_module in replacements.items():
        _set_module(model, name, new_module)
        
    print(f"✅ 成功替换了 {len(replacements)} 个 Bottleneck/BasicBlock 实例。")
    return model
    
def get_quantize_models_imageNet(modelname:str,save_path:str,device="cuda:0",max_cali_num=1000):
    if not torch.cuda.is_available():
        print(f"警告: CUDA 不可用，将使用 CPU。")
        device_str = "cpu"
    elif torch.cuda.device_count() <= 7 and device_str == "cuda:6":
         print(f"警告: 你指定了 {device_str}，但 torch.cuda.device_count() 是 {torch.cuda.device_count()}。将使用 cuda:0。")
         device_str = "cuda:0"

    try:
        model = get_model_imageNet(modelname).to(device)
        if isinstance(model,torchvision.models.resnet.ResNet):
            model = replace_resnet_blocks_with_sequential(model)
        print(f"  > 原始模型 ({modelname}) 加载成功。")
    except Exception as e:
        print(f"  > 错误: 加载模型失败。 {e}")
        sys.exit(1)
    
    try:
        # 你使用测试集作为校准集
        batch_size = 100
        test_loader = getdata_imageNet.get_dataloader_cali(batch_size=batch_size,device=device)
        print(f"  > 测试/校准数据加载器 (Batch Size: {batch_size}) 加载成功。")
        print(f"  > 数据集大小: {len(test_loader.dataset)} (约 {len(test_loader)} 批)")
    except Exception as e:
        print(f"  > 错误: 加载数据失败。 {e}")
        sys.exit(1)
    
    configs = [
        {"bits_w":8,"bits_a":8,"granularity_w":"per-tensor","calib_w":"min-max","calib_a":"min-max"},
        
        {"bits_w":4,"bits_a":8,"granularity_w":"per-tensor","calib_w":"min-max","calib_a":"min-max"},
        {"bits_w":4,"bits_a":8,"granularity_w":"per-channel","calib_w":"min-max","calib_a":"min-max"},
        
        {"bits_w":4,"bits_a":8,"granularity_w":"per-tensor","calib_w":"min-mse","calib_a":"min-max"},
        {"bits_w":4,"bits_a":8,"granularity_w":"per-channel","calib_w":"min-mse","calib_a":"min-max"},
        
        {"bits_w":4,"bits_a":8,"granularity_w":"per-tensor","calib_w":"min-KL","calib_a":"min-max"},
        {"bits_w":4,"bits_a":8,"granularity_w":"per-channel","calib_w":"min-KL","calib_a":"min-max"},
        
        {"bits_w":4,"bits_a":8,"granularity_w":"per-tensor","calib_w":"percentile","calib_a":"min-max"},
        {"bits_w":4,"bits_a":8,"granularity_w":"per-channel","calib_w":"percentile","calib_a":"min-max"},
        
        {"bits_w":4,"bits_a":8,"granularity_w":"per-tensor","calib_w":"ACIQ","calib_a":"min-max"},
        {"bits_w":4,"bits_a":8,"granularity_w":"per-channel","calib_w":"ACIQ","calib_a":"min-max"},
        
        # {"bits_w":4,"bits_a":4,"granularity_w":"per-tensor","calib_w":"min-max","calib_a":"min-max"},
        # {"bits_w":4,"bits_a":4,"granularity_w":"per-channel","calib_w":"min-max","calib_a":"min-max"},
        
        # {"bits_w":4,"bits_a":4,"granularity_w":"per-tensor","calib_w":"min-mse","calib_a":"min-mse"},
        # {"bits_w":4,"bits_a":4,"granularity_w":"per-channel","calib_w":"min-mse","calib_a":"min-mse"},
        
        # {"bits_w":4,"bits_a":4,"granularity_w":"per-tensor","calib_w":"min-KL","calib_a":"min-KL"},
        # {"bits_w":4,"bits_a":4,"granularity_w":"per-channel","calib_w":"min-KL","calib_a":"min-KL"},
        
        # {"bits_w":4,"bits_a":4,"granularity_w":"per-tensor","calib_w":"percentile","calib_a":"percentile"},
        # {"bits_w":4,"bits_a":4,"granularity_w":"per-channel","calib_w":"percentile","calib_a":"percentile"},
        
        # {"bits_w":4,"bits_a":4,"granularity_w":"per-tensor","calib_w":"ACIQ","calib_a":"ACIQ"},
        # {"bits_w":4,"bits_a":4,"granularity_w":"per-channel","calib_w":"ACIQ","calib_a":"ACIQ"},
    ]
    print(QuantizeModels.quantize_models(model,configs,save_path,test_loader,device,max_cali_num=max_cali_num))

def evaluate_models_CIFAR100(model_name:str,model_path:str,device:str):
    if not torch.cuda.is_available():
        print(f"警告: CUDA 不可用，将使用 CPU。")
        device_str = "cpu"
    elif torch.cuda.device_count() <= 7 and device_str == "cuda:6":
         print(f"警告: 你指定了 {device_str}，但 torch.cuda.device_count() 是 {torch.cuda.device_count()}。将使用 cuda:0。")
         device_str = "cuda:0"

    
    try:
        # 你使用测试集作为校准集
        batch_size = 256
        test_loader = utils.get_test_dataloader(batch_size=batch_size)
        print(f"  > 测试/校准数据加载器 (Batch Size: {batch_size}) 加载成功。")
        print(f"  > 数据集大小: {len(test_loader.dataset)} (约 {len(test_loader)} 批)")
    except Exception as e:
        print(f"  > 错误: 加载数据失败。 {e}")
        sys.exit(1)
    
    torch.save(get_model_CIFAR100.get_model(model_name),model_path+"model_origin.pth")
    
    QuantizeModels.evaluate_models(
    model_dir=model_path, 
    device=device,
    test_loader=test_loader)
    
def evaluate_models_imageNet(model_name:str,model_path:str,device:str,max_val_num=0):
    if not torch.cuda.is_available():
        print(f"警告: CUDA 不可用，将使用 CPU。")
        device_str = "cpu"
    elif torch.cuda.device_count() <= 7 and device_str == "cuda:6":
         print(f"警告: 你指定了 {device_str}，但 torch.cuda.device_count() 是 {torch.cuda.device_count()}。将使用 cuda:0。")
         device_str = "cuda:0"
    try:
        # 你使用测试集作为校准集
        batch_size = 1000
        test_loader = getdata_imageNet.get_dataloader_val(batch_size=batch_size,device=device)
        print(f"  > 测试/校准数据加载器 (Batch Size: {batch_size}) 加载成功。")
        print(f"  > 数据集大小: {len(test_loader.dataset)} (约 {len(test_loader)} 批)")
    except Exception as e:
        print(f"  > 错误: 加载数据失败。 {e}")
        sys.exit(1)
    
    torch.save(get_model_imageNet(model_name),model_path+"model_origin.pth")
    
    QuantizeModels.evaluate_models(
    model_dir=model_path, 
    device=device,
    test_loader=test_loader,
    max_val_num=max_val_num
    )
if __name__ == "__main__":
    device = "cuda:0"
    
    # get_quantize_models_imageNet("vgg13","/media/h3c/users/huanghepeng/DCR/models/imageNet/vgg13/DCR/",device,max_cali_num=300)
    # evaluate_models_imageNet("vgg13","/media/h3c/users/huanghepeng/DCR/models/imageNet/vgg13/DCR/",device,max_val_num=2000)
    
    # get_quantize_models_imageNet("vgg16","/media/h3c/users/huanghepeng/DCR/models/imageNet/vgg16/DCR/",device,max_cali_num=300)
    # evaluate_models_imageNet("vgg16","/media/h3c/users/huanghepeng/DCR/models/imageNet/vgg16/DCR/",device,max_val_num=2000)
    
    # # device = "cuda:1"
    # get_quantize_models_imageNet("vgg19","/media/h3c/users/huanghepeng/DCR/models/imageNet/vgg19/DCR/",device,max_cali_num=300)
    # evaluate_models_imageNet("vgg19","/media/h3c/users/huanghepeng/DCR/models/imageNet/vgg19/DCR/",device,max_val_num=2000)
    
    # get_quantize_models_imageNet("mobilenet_v2","/media/h3c/users/huanghepeng/DCR/models/imageNet/mobilenet_v2/DCR/",device,max_cali_num=300)
    # evaluate_models_imageNet("mobilenet_v2","/media/h3c/users/huanghepeng/DCR/models/imageNet/mobilenet_v2/DCR/",device,max_val_num=2000)
    
    # device = "cuda:2"
    # get_quantize_models_imageNet("mobilenet_v3_large","/media/h3c/users/huanghepeng/DCR/models/imageNet/mobilenet_v3_large/DCR/",device,max_cali_num=300)
    # evaluate_models_imageNet("mobilenet_v3_large","/media/h3c/users/huanghepeng/DCR/models/imageNet/mobilenet_v3_large/DCR/",device,max_val_num=2000)
    
    # get_quantize_models_imageNet("resnet18","/media/h3c/users/huanghepeng/DCR/models/imageNet/resnet18/DCR/",device,max_cali_num=300)
    # evaluate_models_imageNet("resnet18","/media/h3c/users/huanghepeng/DCR/models/imageNet/resnet18/DCR/",device,max_val_num=2000)
    
    # get_quantize_models_imageNet("resnet34","/media/h3c/users/huanghepeng/DCR/models/imageNet/resnet34/DCR/",device,max_cali_num=300)
    # evaluate_models_imageNet("resnet34","/media/h3c/users/huanghepeng/DCR/models/imageNet/resnet34/DCR/",device,max_val_num=2000)
    
    # device = "cuda:3"
    # get_quantize_models_imageNet("resnet34","/media/h3c/users/huanghepeng/DCR/models/imageNet/resnet34/DCR/",device,max_cali_num=300)
    # evaluate_models_imageNet("resnet34","/media/h3c/users/huanghepeng/DCR/models/imageNet/resnet34/DCR/",device,max_val_num=2000)
    
    # get_quantize_models_imageNet("resnet50","/media/h3c/users/huanghepeng/DCR/models/imageNet/resnet50/DCR/",device,max_cali_num=300)
    # evaluate_models_imageNet("resnet50","/media/h3c/users/huanghepeng/DCR/models/imageNet/resnet50/DCR/",device,max_val_num=2000)
    
    get_quantize_models_imageNet("resnet101","/media/h3c/users/huanghepeng/DCR/models/imageNet/resnet101/DCR/",device,max_cali_num=300)
    evaluate_models_imageNet("resnet101","/media/h3c/users/huanghepeng/DCR/models/imageNet/resnet101/DCR/",device,max_val_num=2000)
    
    get_quantize_models_imageNet("resnet152","/media/h3c/users/huanghepeng/DCR/models/imageNet/resnet152/DCR/",device,max_cali_num=300)
    evaluate_models_imageNet("resnet152","/media/h3c/users/huanghepeng/DCR/models/imageNet/resnet152/DCR/",device,max_val_num=2000)