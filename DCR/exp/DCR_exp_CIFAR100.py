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
from methods import QuantizeModels

def get_quantize_models_CIFAR100(modelname:str,save_path:str,device="cuda:0"):
    if not torch.cuda.is_available():
        print(f"警告: CUDA 不可用，将使用 CPU。")
        device_str = "cpu"
    elif torch.cuda.device_count() <= 7 and device_str == "cuda:6":
         print(f"警告: 你指定了 {device_str}，但 torch.cuda.device_count() 是 {torch.cuda.device_count()}。将使用 cuda:0。")
         device_str = "cuda:0"

    try:
        model = get_model.get_model(modelname).to(device)
        print(f"  > 原始模型 ({modelname}) 加载成功。")
    except Exception as e:
        print(f"  > 错误: 加载模型失败。 {e}")
        sys.exit(1)
    
    try:
        # 你使用测试集作为校准集
        batch_size = 256
        test_loader = utils.get_test_dataloader(batch_size=batch_size)
        print(f"  > 测试/校准数据加载器 (Batch Size: {batch_size}) 加载成功。")
        print(f"  > 数据集大小: {len(test_loader.dataset)} (约 {len(test_loader)} 批)")
    except Exception as e:
        print(f"  > 错误: 加载数据失败。 {e}")
        sys.exit(1)
    
    configs = [
        {"bits_w":8,"bits_a":8,"granularity_w":"per-tensor","calib_w":"min-max","calib_a":"min-max"},
        {"bits_w":4,"bits_a":4,"granularity_w":"per-tensor","calib_w":"min-max","calib_a":"min-max"},
        {"bits_w":4,"bits_a":4,"granularity_w":"per-channel","calib_w":"min-max","calib_a":"min-max"},
        {"bits_w":4,"bits_a":4,"granularity_w":"per-tensor","calib_w":"min-mse","calib_a":"min-mse"},
        {"bits_w":4,"bits_a":4,"granularity_w":"per-channel","calib_w":"min-mse","calib_a":"min-mse"},
        {"bits_w":4,"bits_a":4,"granularity_w":"per-tensor","calib_w":"ACIQ","calib_a":"min-mse"},
        {"bits_w":4,"bits_a":4,"granularity_w":"per-channel","calib_w":"ACIQ","calib_a":"min-mse"},
        {"bits_w":4,"bits_a":4,"granularity_w":"per-tensor","calib_w":"min-KL","calib_a":"min-KL"},
        {"bits_w":4,"bits_a":4,"granularity_w":"per-tensor","calib_w":"min-max","calib_a":"min-KL"},
        {"bits_w":4,"bits_a":4,"granularity_w":"per-channel","calib_w":"min-KL","calib_a":"min-KL"},
        {"bits_w":4,"bits_a":4,"granularity_w":"per-channel","calib_w":"min-KL","calib_a":"min-max"},
        {"bits_w":4,"bits_a":4,"granularity_w":"per-channel","calib_w":"min-max","calib_a":"min-KL"},
        {"bits_w":4,"bits_a":4,"granularity_w":"per-tensor","calib_w":"min-mse","calib_a":"min-KL"},
        {"bits_w":4,"bits_a":4,"granularity_w":"per-tensor","calib_w":"min-KL","calib_a":"min-mse"},
        {"bits_w":4,"bits_a":4,"granularity_w":"per-channel","calib_w":"min-mse","calib_a":"min-KL"},
        {"bits_w":4,"bits_a":4,"granularity_w":"per-channel","calib_w":"min-KL","calib_a":"min-mse"},
        {"bits_w":4,"bits_a":4,"granularity_w":"per-tensor","calib_w":"percentile","calib_a":"percentile"},
        {"bits_w":4,"bits_a":4,"granularity_w":"per-channel","calib_w":"percentile","calib_a":"percentile"},
    ]
    print(QuantizeModels.quantize_models(model,configs,save_path,test_loader,device))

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
    
    torch.save(get_model.get_model(model_name),model_path+"model_origin.pth")
    
    QuantizeModels.evaluate_models(
    model_dir=model_path, 
    device=device,
    test_loader=test_loader)

if __name__ == "__main__":
    device = "cuda:5"
    #get_quantize_models_CIFAR100("vgg19","/media/h3c/users/huanghepeng/DCR/models/CIFAR100/vgg19/",device)
    #evaluate_models_CIFAR100("vgg13","/media/h3c/users/huanghepeng/DCR/models/CIFAR100/vgg13/",device)
    
    get_quantize_models_CIFAR100("vgg13","/media/h3c/users/huanghepeng/DCR/models/CIFAR100/vgg13/",device)
    evaluate_models_CIFAR100("vgg13","/media/h3c/users/huanghepeng/DCR/models/CIFAR100/vgg13/",device)

    get_quantize_models_CIFAR100("resnet50","/media/h3c/users/huanghepeng/DCR/models/CIFAR100/resnet50/",device)
    evaluate_models_CIFAR100("resnet50","/media/h3c/users/huanghepeng/DCR/models/CIFAR100/resnet50/",device)

    get_quantize_models_CIFAR100("resnet101","/media/h3c/users/huanghepeng/DCR/models/CIFAR100/resnet101/",device)
    evaluate_models_CIFAR100("resnet101","/media/h3c/users/huanghepeng/DCR/models/CIFAR100/resnet101/",device)
    
    get_quantize_models_CIFAR100("mobilenet","/media/h3c/users/huanghepeng/DCR/models/CIFAR100/mobilenet/",device)
    evaluate_models_CIFAR100("mobilenet","/media/h3c/users/huanghepeng/DCR/models/CIFAR100/mobilenet/",device)
    
    get_quantize_models_CIFAR100("vgg16","/media/h3c/users/huanghepeng/DCR/models/CIFAR100/vgg16/",device)
    evaluate_models_CIFAR100("vgg16","/media/h3c/users/huanghepeng/DCR/models/CIFAR100/vgg16/",device)
    
    get_quantize_models_CIFAR100("vgg19","/media/h3c/users/huanghepeng/DCR/models/CIFAR100/vgg19/",device)
    evaluate_models_CIFAR100("vgg19","/media/h3c/users/huanghepeng/DCR/models/CIFAR100/vgg19/",device)
    
    get_quantize_models_CIFAR100("resnet34","/media/h3c/users/huanghepeng/DCR/models/CIFAR100/resnet34/",device)
    evaluate_models_CIFAR100("resnet34","/media/h3c/users/huanghepeng/DCR/models/CIFAR100/resnet34/",device)
    
    get_quantize_models_CIFAR100("resnet18","/media/h3c/users/huanghepeng/DCR/models/CIFAR100/resnet18/",device)
    evaluate_models_CIFAR100("resnet18","/media/h3c/users/huanghepeng/DCR/models/CIFAR100/resnet18/",device)
    
    get_quantize_models_CIFAR100("resnet152","/media/h3c/users/huanghepeng/DCR/models/CIFAR100/resnet152/",device)
    evaluate_models_CIFAR100("resnet152","/media/h3c/users/huanghepeng/DCR/models/CIFAR100/resnet152/",device)