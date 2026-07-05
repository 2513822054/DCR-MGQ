import torch
import torch.nn as nn
import json
import argparse
import copy
from typing import Dict, Any
import os

def generate_default_config(
    bits_w: int, 
    bits_a: int, 
    symmetric_w: bool, 
    symmetric_a: bool,
    granularity_w: str, 
    granularity_a: str,
    calib_w: str, 
    calib_a: str
) -> Dict[str, Any]:
    """
    根据传入的参数，生成权重和激活的默认配置模板。
    """
    
    # 权重(Weight)的默认配置
    default_weight_config = {
        "n_bits": bits_w,
        "symmetric": symmetric_w,
        "granularity": granularity_w,
        "calibration_method": calib_w
    }
    
    # 激活(Activation)的默认配置
    default_activation_config = {
        "n_bits": bits_a,
        "symmetric": symmetric_a,
        "granularity": granularity_a,
        "calibration_method": calib_a
    }
    
    # 模板1: 适用于有权重和激活的层 (Conv, Linear)
    layer_template = {
        "quantize": True,
        "type": "",  # 将在遍历时填充
        "weight": copy.deepcopy(default_weight_config),
        "activation": copy.deepcopy(default_activation_config)
    }
    
    # 模板2: 适用于只有激活的层 (ReLU, ReLU6)
    act_template = {
        "quantize": True,
        "type": "", # 将在遍历时填充
        "activation": copy.deepcopy(default_activation_config)
    }
    
    return layer_template, act_template

def generate_quant_config(
    model: nn.Module, 
    output_path: str,
    bits_w: int = 8, 
    bits_a: int = 8, 
    symmetric_w: bool = False, 
    symmetric_a: bool = False,
    granularity_w: str = 'per-channel', 
    granularity_a: str = 'per-tensor',
    calib_w: str = 'min-max', 
    calib_a: str = 'min-max',
):
    """
    遍历PyTorch模型，为Conv2d, Linear, 和 ReLU/ReLU6 层生成量化配置文件。
    
    参数:
    - model: 待分析的PyTorch模型 (nn.Module)
    - output_path: 生成的JSON配置文件的保存路径
    - ... (其他参数): 用于设置默认的量化配置
    """
    
    print(f"Generating quantization config for model: {model.__class__.__name__}")
    
    # 1. 获取默认配置模板
    layer_template, act_template = generate_default_config(
        bits_w, bits_a, symmetric_w, symmetric_a, 
        granularity_w, granularity_a, calib_w, calib_a
    )
    
    quant_config = {}
    
    # 2. 遍历模型的所有命名模块
    for name, module in model.named_modules():
        if name == "":  # 跳过根模块本身
            continue
            
        # 3. 筛选目标层
        
        # A. 卷积层和全连接层 (有权重和激活)
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            config = copy.deepcopy(layer_template)
            config["type"] = module.__class__.__name__
            quant_config[name] = config
            print(f"  [Layer] Found: {name} ({config['type']})")
        
        # B. 激活层 (只有激活)
        elif isinstance(module, (nn.ReLU, nn.ReLU6)):
            config = copy.deepcopy(act_template)
            config["type"] = module.__class__.__name__
            quant_config[name] = config
            print(f"  [Act]   Found: {name} ({config['type']})")
            
        # C. 忽略所有其他层 (如 BatchNorm2d, Sequential, BottleNeck, AvgPool等)
        else:
            pass
            
    # 4. 保存为JSON文件
    try:
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(quant_config, f, indent=4, ensure_ascii=False)
        
        print(f"\n✅ 成功生成量化配置文件: {output_path}")
        print(f"    共配置了 {len(quant_config)} 个层/激活。")
        
    except IOError as e:
        print(f"\n❌ 错误：无法写入文件 {output_path}. 原因: {e}")
    except Exception as e:
        print(f"\n❌ 发生未知错误: {e}")
        

def generate_mgq_configs(
    model: nn.Module, 
    dataloader: torch.utils.data.DataLoader,
    device: torch.device,
    output_dir: str,
    bits_w: int = 8, 
    bits_a: int = 8, 
    symmetric_w: bool = False, 
    symmetric_a: bool = False,
    calib_w: str = 'min-max', 
    calib_a: str = 'min-max',
    num_mgq_steps: int = -1,
    MGQ_value_path: str = None, 
):
    """
    基于 MGQ 敏感度指标生成一系列混合粒度量化配置文件（Block 级别）。
    """
    print(f"\n--- Starting MGQ Config Generation for {model.__class__.__name__} (Block-Wise) ---")
    
    os.makedirs(output_dir, exist_ok=True)
    
    mgq_results = None
    
    # ============================================================
    # 1. 获取 MGQ 指标
    # ============================================================
    if MGQ_value_path is not None and os.path.exists(MGQ_value_path):
        print(f"1. Loading pre-computed MGQ metrics from: {MGQ_value_path}")
        try:
            with open(MGQ_value_path, 'r', encoding='utf-8') as f:
                mgq_results = json.load(f)
            print("   -> Successfully loaded.")
        except Exception as e:
            print(f"   -> Error loading file: {e}. Will recalculate metrics.")
            mgq_results = None

    if mgq_results is None:
        print("1. Calculating MGQ metrics (Hessian & KL)... This may take a while.")
        from methods import MGQ 
        mgq_results = MGQ.get_MGQ_value_block_wise(
            model=model, 
            dataloader=dataloader, 
            device=device, 
            num_batches=1, 
            num_iters=50
        )
        
        analysis_save_path = os.path.join(output_dir, "mgq_analysis_report.json")
        try:
            with open(analysis_save_path, 'w', encoding='utf-8') as f:
                json.dump(mgq_results, f, indent=4, ensure_ascii=False)
            print(f"   -> ✅ MGQ Analysis Report saved to: {analysis_save_path}")
        except Exception as e:
            print(f"   -> ❌ Error saving analysis report: {e}")

    # ============================================================
    # 2. 建立 Block 到 Layers 的映射
    # ============================================================
    # mgq_results 中的每一项代表一个 Block (或独立的 Layer)
    # 我们需要知道每个 Block 下面有哪些具体的 Conv/Linear 层需要被配置
    
    block_layer_map = {} # { "block_name": ["layer1.0.conv1", "layer1.0.conv2", ...] }
    
    # 辅助函数：递归查找模块下的所有 Conv/Linear 层名称
    def get_all_leaf_layers(module, prefix):
        leaves = []
        for name, m in module.named_modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                # 构建全名
                if prefix == "":
                    full_name = name
                elif name == "":
                    full_name = prefix
                else:
                    full_name = f"{prefix}.{name}"
                leaves.append(full_name)
        return leaves

    for item in mgq_results:
        group_name = item['name'] # e.g., "layer1.0", "conv1", "fc"
        
        # 找到对应的模块实例
        try:
            if hasattr(model, 'get_submodule'):
                submodule = model.get_submodule(group_name)
            else:
                if group_name == "":
                    submodule = model
                else:
                    submodule = model
                    for part in group_name.split('.'):
                        if part.isdigit():
                            submodule = submodule[int(part)]
                        else:
                            submodule = getattr(submodule, part)
        except Exception as e:
            print(f"   -> Warning: Could not access submodule '{group_name}'. Skipping. {e}")
            continue
            
        # 获取该 Block 下所有的 Conv/Linear 层
        layers_in_block = get_all_leaf_layers(submodule, group_name)
        if layers_in_block:
            block_layer_map[group_name] = layers_in_block

    # ============================================================
    # 3. 对 Block 按 MGQ_value 降序排序
    # ============================================================
    # 这里的 sorted_blocks 包含了 Block 的名称和 MGQ 值
    sorted_blocks = sorted(mgq_results, key=lambda x: x['MGQ_value'], reverse=True)
    
    # 过滤掉没有对应层的 Block (如果有的话)
    sorted_blocks = [b for b in sorted_blocks if b['name'] in block_layer_map]
    
    print("\n2. Block Sensitivity Ranking (Top 10):")
    print(f"{'Block Name':<40} | {'MGQ Value':<10}")
    print("-" * 55)
    for item in sorted_blocks[:]:
        print(f"{item['name']:<40} | {item['MGQ_value']:.4f}")

    # 检查 FC 是否在列表中 (调试用)
    fc_found = any('fc' in item['name'] for item in sorted_blocks)
    if not fc_found:
        print("... (Warning: 'fc' layer NOT found in ranking list!)")

    total_blocks = len(sorted_blocks)
    
    # ============================================================
    # 4. 确定要生成的步骤 (基于 Block 数量)
    # ============================================================
    if num_mgq_steps == -1 or num_mgq_steps > total_blocks:
        steps = range(total_blocks + 1) # [0, 1, ..., N]
    else:
        import numpy as np
        steps = np.linspace(0, total_blocks, num_mgq_steps, dtype=int)
        steps = sorted(list(set(steps)))

    # ============================================================
    # 5. 生成配置文件 (Block 级控制)
    # ============================================================
    print(f"\n3. Generating {len(steps)} MGQ config files in '{output_dir}'...")
    
    # 获取模板
    layer_template, act_template = generate_default_config(
        bits_w, bits_a, symmetric_w, symmetric_a, 
        "per-tensor", "per-tensor", calib_w, calib_a
    )
    
    # 构建全 Per-Tensor 的基础配置
    base_quant_config = {}
    for name, module in model.named_modules():
        if name == "": continue
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            config = copy.deepcopy(layer_template)
            config["type"] = module.__class__.__name__
            config["weight"]["granularity"] = "per-tensor"
            config["activation"]["granularity"] = "per-tensor"
            base_quant_config[name] = config
        elif isinstance(module, (nn.ReLU, nn.ReLU6)):
            config = copy.deepcopy(act_template)
            config["type"] = module.__class__.__name__
            config["activation"]["granularity"] = "per-tensor"
            base_quant_config[name] = config

    generated_files = []
    
    for k in steps:
        # k 表示前 k 个 Block 使用 Per-Channel
        current_config = copy.deepcopy(base_quant_config)
        
        # 获取前 k 个 Block 的名称
        top_k_block_names = [item['name'] for item in sorted_blocks[:k]]
        
        # 将这些 Block 中的**所有**层修改为 Per-Channel
        for block_name in top_k_block_names:
            layers = block_layer_map[block_name]
            for layer_name in layers:
                if layer_name in current_config:
                    current_config[layer_name]["weight"]["granularity"] = "per-channel"
                else:
                    print(f"   Warning: Layer '{layer_name}' (in block {block_name}) not found in base config.")
        
        filename = f"mgq_top{k}_blocks_per_channel.json"
        filepath = os.path.join(output_dir, filename)
        
        try:
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(current_config, f, indent=4, ensure_ascii=False)
            generated_files.append(filepath)
        except IOError as e:
            print(f"   -> Error saving {filename}: {e}")

    print(f"\n✅ Generated {len(generated_files)} configs.")
    return generated_files