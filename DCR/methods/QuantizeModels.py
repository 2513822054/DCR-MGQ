import torch
import torch.nn as nn
import torch.nn.functional as F
import copy
from typing import Dict, Any, Tuple, List
import torch.ao.quantization
from tqdm import tqdm
import json
import glob
from typing import Dict, Any, Tuple, List
import os,sys
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.join(current_dir, '..')
if project_root not in sys.path:
    sys.path.append(project_root)
os.chdir(project_root) # ⬅️ 将当前工作目录更改为 DCR
from datasets.CIFAR100 import get_model,utils
from methods.QuantizationPipeline import QuantizationPipeline
# ==============================================================================
# 5. 示例运行 (Example Usage)
# ==============================================================================

def quantize_and_save_model(
    model, 
    output_name:str,
    config_path: str, 
    save_path: str, 
    calib_loader: torch.utils.data.DataLoader,
    device: torch.device,
    max_cali_num=1000
) -> str:
    """
    (修改版) 执行伪量化流程，并将伪量化后的模型保存到指定路径。
    
    Args:
        model (nn.Module): 原始的 FP32 模型 (将被 Pipeline 深度拷贝)。
        output_name (str): 唯一的配置后缀 (e.g., "_W8A8_...").
        config_path (str): 特定于此模型的 JSON 配置文件路径。
        save_path (str): *基*目录，用于保存模型。
        calib_loader: 校准数据加载器。
        device: 设备。
        
    Returns:
        str: 成功保存的模型路径，如果失败则为空字符串。
    """
    print(f"  > [quantize_and_save] 正在生成: model{output_name}.pth")
    
    # 1. 加载此模型特定的配置
    with open(config_path, 'r') as f:
        quant_config = json.load(f)
        
    # 2. 运行量化 Pipeline
    # (Pipeline 内部会 deepcopy 传入的 model)
    pipeline = QuantizationPipeline(model=model, config=quant_config,max_cali_num=max_cali_num)
    quantized_model = pipeline.run(calib_loader=calib_loader)

    # 3. 构造最终保存路径并保存
    model_filename = f"model{output_name}.pth"
    full_model_save_path = os.path.join(save_path, model_filename)
    
    torch.save(quantized_model, full_model_save_path)
    print(f"  > ✅ 模型已保存到: {full_model_save_path}")
    return full_model_save_path

def quantize_models(
    origin_model,
    configs:list,
    save_path:str,
    calib_loader: torch.utils.data.DataLoader,
    device: torch.device,
    max_cali_num=1000
)-> List[Dict[str, str]]:
    """
    批量化执行“生成配置”和“量化模型”的流水线。
    
    Args:
        origin_model (nn.Module): 原始的 FP32 模型
        configs (list): 包含多组量化参数的列表。
            e.g., {'w8a8': {'bits_w': 8, ...}, 'w4a8': {'bits_w': 4, ...}}
        save_path (str): 保存所有 config 和 model 的基目录。
        calib_loader: 校准数据加载器。
        device: 设备。
        
    Returns:
        List[Dict[str, str]]: 可用于 evaluate_models 的模型信息列表。
    """
    print("\n--- [quantize_models] 开始批量生成量化模型 ---")
    
    # 确保保存路径存在
    os.makedirs(save_path, exist_ok=True)
    
    generated_models_info = []

    for params in configs:
        print(f"\n* 正在处理配置: '{str(params)}'")
        
        # 1. 提取参数 (使用 .get() 提供默认值)
        bits_w = params.get('bits_w', 8)
        bits_a = params.get('bits_a', 8)
        granularity_w = params.get('granularity_w', 'per-channel')
        calib_w = params.get('calib_w', 'min-max')
        calib_a = params.get('calib_a', 'min-max')
        
        # 2. 生成唯一的名称后缀
        output_name_suffix = f"_W{bits_w}A{bits_a}_{granularity_w}_{calib_w}_{calib_a}"
        
        # 3. 生成配置文件
        config_filename = f"config{output_name_suffix}.json"
        full_config_path = os.path.join(save_path, config_filename)
        
        from tools import generate_config
        generate_config.generate_quant_config(
            model=origin_model,
            output_path=full_config_path,
            **params # 传递所有参数
        )
        
        # 4. 生成量化模型
        # (save_path 在这里是基目录)
        model_save_path = quantize_and_save_model(
            model=origin_model, # 传入原始模型
            output_name=output_name_suffix, # 传入后缀
            config_path=full_config_path, # 传入刚生成的配置路径
            save_path=save_path, # 传入基目录
            calib_loader=calib_loader,
            device=device,
            max_cali_num=max_cali_num
        )
        
        # 5. 收集信息用于评估
        if model_save_path:
            generated_models_info.append({
                'name': f"Quant{output_name_suffix}",
                'path': model_save_path,
                'config_path': full_config_path # 关键：评估时需要
            })

    print("\n--- ✅ [quantize_models] 批量量化完成 ---")
    return generated_models_info

def quantize_model_by_config_json(
    origin_model,
    config_path:list,
    save_path:str,
    calib_loader: torch.utils.data.DataLoader,
    device: torch.device,
    max_cali_num=1000,
)-> List[Dict[str, str]]:
    """
    批量化执行“生成配置”和“量化模型”的流水线。
    
    Args:
        origin_model (nn.Module): 原始的 FP32 模型
        configs (list): 包含多组量化参数的列表。
            e.g., {'w8a8': {'bits_w': 8, ...}, 'w4a8': {'bits_w': 4, ...}}
        save_path (str): 保存所有 config 和 model 的基目录。
        calib_loader: 校准数据加载器。
        device: 设备。
        
    Returns:
        List[Dict[str, str]]: 可用于 evaluate_models 的模型信息列表。
    """
    print("\n--- [quantize_models] 开始针对某一个json生成模型 ---")
    
    # 确保保存路径存在
    os.makedirs(save_path, exist_ok=True)
    
    generated_models_info = []
        
    # 4. 生成量化模型
    # (save_path 在这里是基目录)
    model_save_path = quantize_and_save_model(
        model=origin_model, # 传入原始模型
        output_name="calibration_test", # 传入后缀
        config_path=config_path, # 传入刚生成的配置路径
        save_path=save_path, # 传入基目录
        calib_loader=calib_loader,
        device=device,
        max_cali_num=max_cali_num,
    )
    
    # 5. 收集信息用于评估
    if model_save_path:
        generated_models_info.append({
            'path': model_save_path,
            'config_path': config_path # 关键：评估时需要
        })

    print("\n--- ✅ [quantize_models] 批量量化完成 ---")
    return generated_models_info
def quantize_models_from_directory(
    origin_model: nn.Module,
    config_dir: str,  # 修改：传入包含 json 文件的目录路径
    save_path: str,   # 模型保存的基目录
    calib_loader: torch.utils.data.DataLoader,
    device: torch.device,
    max_cali_num: int = 1000,
) -> List[Dict[str, str]]:
    """
    读取指定路径下的所有 config.json 文件，并批量生成对应的量化模型。
    
    Args:
        origin_model (nn.Module): 原始的 FP32 模型
        config_dir (str): 包含配置文件的文件夹路径
        save_path (str): 生成的模型 .pth 文件保存的基目录
        calib_loader: 校准数据加载器
        device: 设备
        max_cali_num: 最大校准样本数
        
    Returns:
        List[Dict[str, str]]: 模型信息列表，包含模型路径和对应的配置路径。
    """
    print(f"\n--- [quantize_models] 开始扫描目录并批量生成模型: {config_dir} ---")
    
    # 1. 确保模型保存路径存在
    os.makedirs(save_path, exist_ok=True)
    
    # 2. 查找所有 .json 文件
    json_files = glob.glob(os.path.join(config_dir, "*.json"))
    
    # 过滤掉非 config 文件 (例如之前生成的 report 文件)
    config_files = [f for f in json_files if "analysis_report" not in os.path.basename(f)]
    config_files.sort() # 排序以保证处理顺序一致
    
    if not config_files:
        print(f"  -> ⚠️ 警告: 在 {config_dir} 下未找到任何有效的 .json 配置文件。")
        return []

    print(f"  -> 找到 {len(config_files)} 个配置文件，开始处理...")
    
    generated_models_info = []

    for config_path in config_files:
        # 从文件名提取标识符
        # 例如: "/path/to/mgq_top5_per_channel.json" -> "mgq_top5_per_channel"
        filename = os.path.basename(config_path)
        file_stem = os.path.splitext(filename)[0]
        
        print(f"\n  >> [Processing] 正在处理配置: {filename}")
        
        try:
            # 3. 生成量化模型
            # output_name 将被用作模型文件名的后缀，例如 model_{output_name}.pth
            model_save_path = quantize_and_save_model(
                model=origin_model,       # 传入原始模型 (内部应deepcopy)
                output_name=file_stem,    # 使用配置名作为后缀，确保文件名唯一
                config_path=config_path,  # 当前的配置文件路径
                save_path=save_path,      # 模型保存目录
                calib_loader=calib_loader,
                device=device,
                max_cali_num=max_cali_num,
            )
            
            # 4. 收集信息用于评估
            if model_save_path:
                generated_models_info.append({
                    'name': f"Quant_{file_stem}", # 给个好读的名字用于评估报告
                    'path': model_save_path,
                    'config_path': config_path    # 关键：评估时需要用来重建 QReLU 结构
                })
                
        except Exception as e:
            print(f"  -> ❌ 错误: 根据配置 {filename} 生成模型失败。")
            print(f"     原因: {e}")
            # 继续处理下一个文件，不要崩溃
            continue

    print(f"\n--- ✅ [quantize_models] 批量量化完成。成功生成 {len(generated_models_info)}/{len(config_files)} 个模型 ---")
    return generated_models_info
# ==============================================================================
# 2. 模块化函数 - 模型评估 (evaluate_models.py)
# ==============================================================================

def evaluate_model(
    model: nn.Module, 
    loader: torch.utils.data.DataLoader, 
    criterion: nn.Module, 
    device: torch.device,
    max_val_num:int=0,
) -> Tuple[float, float]:
    """
    (辅助函数) 在指定数据集上评估单个模型的损失和准确率。
    """
    model.eval()
    model.to(device)
    
    total_loss = 0.0
    correct = 0
    total = 0
    
    nownum = 0
    with torch.no_grad():
        # leave=False 确保 tqdm 进度条在循环结束时消失
        for data, labels in tqdm(loader, desc="Evaluating", leave=False):
            images, labels = data.to(device), labels.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            total_loss += loss.item() * images.size(0)
            
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            nownum+=loader.batch_size
            if max_val_num!=0 and nownum>max_val_num:
                break
            
    avg_loss = total_loss / total
    accuracy = 100 * correct / total
    
    return avg_loss, accuracy

# ==============================================================================
# 2. 你的新函数 (已修改)
# ==============================================================================

def evaluate_models(
    model_dir: str, 
    device: torch.device,
    test_loader: torch.utils.data.DataLoader,
    max_val_num:int=0
):
    """
    (修改版) 统一评估在指定目录下的所有 .pth 模型文件。
    
    Args:
        model_dir: 包含 .pth 和 .json 文件的目录路径。
        device: 评估设备。
        test_loader: 测试数据集加载器。
    """
    print(f"\n--- [evaluate_models] 开始统一评估 ---")
    print(f"--- 扫描目录: {model_dir} ---")
    
    criterion = nn.CrossEntropyLoss()
    results = []

    # 1. 扫描目录并构建评估列表
    # (自动查找 .pth 文件及其对应的 .json 配置文件)
    models_to_evaluate_info = []
    
    # 查找所有 .pth 文件
    model_file_paths = glob.glob(os.path.join(model_dir, "*.pth"))
    if not model_file_paths:
        print(f"警告: 在 {model_dir} 中未找到任何 .pth 文件。")
        return

    for model_path in model_file_paths:
        filename = os.path.basename(model_path)
        
        # 移除 .pth 扩展名
        model_name_base = os.path.splitext(filename)[0] 
        
        config_path = None
        model_display_name = model_name_base # 默认显示名称
        
        # 检查是否为量化模型 (遵循 'model{suffix}.pth' 约定)
        if model_name_base.startswith("model_"):
            # 提取 Suffix (e.g., '_W8A8_per-channel_...')
            suffix = model_name_base[len("model"):] 
            
            # 查找对应的 config 文件
            config_filename = f"config{suffix}.json"
            potential_config_path = os.path.join(model_dir, config_filename)
            
            if os.path.exists(potential_config_path):
                # 找到了！这是一个量化模型
                config_path = potential_config_path
                model_display_name = f"Quant{suffix}" # 设定一个清晰的显示名称
            else:
                # 这是一个 .pth 文件，但没有对应的 config
                # 可能是一个 FP32 基线模型，我们重命名它
                model_display_name = f"FP32_{model_name_base}"

        models_to_evaluate_info.append({
            'name': model_display_name,
            'path': model_path,
            'config_path': config_path # 如果是 FP32，则为 None
        })

    # 2. 循环评估
    for info in models_to_evaluate_info:
        name = info['name']
        path = info['path']
        config_path = info['config_path']
        
        print(f"\n* 正在评估模型: {name} (来自: {path})")
        
        # try:
            
        model_to_eval = torch.load(path).to(device)
        # 4. 评估
        loss, acc = evaluate_model(model_to_eval, test_loader, criterion, device,max_val_num=max_val_num)
        
        results.append({'name': name, 'loss': loss, 'acc': acc})

        # except Exception as e:
        #     print(f"  > 评估 {name} 时发生严重错误: {e}")
        #     results.append({'name': name, 'loss': -1, 'acc': -1})
    
    # 3. 打印最终结果
    # 构造输出内容
    output_lines = []
    
    header_separator = "="*70
    line_separator = f"|{'-'*47}|{'-'*12}|{'-'*12}|"
    
    output_lines.append(header_separator)
    output_lines.append(" 📊 统一评估结果")
    output_lines.append(header_separator)
    output_lines.append(f"| {'模型名称':<45} | {'损失 (Loss)':<10} | {'准确率 (Acc)':<10} |")
    output_lines.append(line_separator)
    
    for res in results:
        loss_str = f"{res['loss']:.4f}" if res['loss'] != -1 else "ERROR"
        acc_str = f"{res['acc']:.2f}%" if res['acc'] != -1 else "ERROR"
        result_line = f"| {res['name']:<45} | {loss_str:<10} | {acc_str:<10} |"
        output_lines.append(result_line)

    output_lines.append(header_separator)
    
    # 打印到控制台
    for line in output_lines:
        print(line)

    # 写入到 TXT 文件
    result_file_path = os.path.join(model_dir, "result.txt")
    try:
        with open(result_file_path, 'w', encoding='utf-8') as f:
            f.write("\n".join(output_lines) + "\n")
        print(f"\n✅ 评估结果已成功保存到: {result_file_path}")
    except Exception as e:
        print(f"\n❌ 警告: 无法将结果保存到文件 {result_file_path}。错误: {e}")