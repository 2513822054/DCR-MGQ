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
from datasets.imageNet import getdata as getdata_imageNet

def get_KL_divergence_metric(weight: torch.Tensor, epsilon=1e-8) -> float:
    """
    计算权重张量的平均 KL 散度 D^ell (论文公式 1 & 2)
    """
    if weight.ndim < 2: # 忽略 bias 或 1D 参数
        return 0.0
        
    n_channels = weight.shape[0]
    w_flat = weight.reshape(n_channels, -1).detach().float()
    
    # Global stats
    mu_global = w_flat.mean()
    var_global = w_flat.var(unbiased=False)
    
    # Channel stats
    mu_channel = w_flat.mean(dim=1)
    var_channel = w_flat.var(dim=1, unbiased=False)
    
    # Stability
    var_global = torch.max(var_global, torch.tensor(epsilon, device=weight.device))
    var_channel = torch.clamp(var_channel, min=epsilon)

    # Formula (1)
    term1 = torch.log(var_channel) - torch.log(var_global)
    term2 = (var_global + (mu_global - mu_channel)**2) / var_channel
    D_i = 0.5 * (term1 + term2 - 1.0)
    
    # Formula (2)
    return D_i.mean().item()

def get_MGQ_value_block_wise(
    model: nn.Module, 
    dataloader: torch.utils.data.DataLoader, 
    device: torch.device, 
    num_batches: int = 1, 
    num_iters: int = 20
) -> List[Dict[str, Any]]:
    """
    计算 Hessian 谱半径，并结合 KL 散度计算 MGQ 指标。
    
    Returns:
        List[Dict]: 包含 name, value(lambda), KL, MGQ_value(alpha) 等信息
    """
    
    model.eval()
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    
    # 1. 数据准备
    inputs, targets = [], []
    data_iter = iter(dataloader)
    for _ in range(num_batches):
        try:
            img, label = next(data_iter)
            inputs.append(img)
            targets.append(label)
        except StopIteration:
            break
    
    if not inputs:
        raise ValueError("DataLoader is empty!")
        
    inputs = torch.cat(inputs).to(device)
    targets = torch.cat(targets).to(device)

    # 2. 参数分组 (ResNet Block 策略)

    target_groups = []
    processed_params = set() 

    # 辅助函数：处理一组参数并添加到 target_groups
    def add_group(name, params, g_type, out_channels):
        if not params: return
        # 确保参数未被处理
        if any(p in processed_params for p in params): return
        
        # 计算该组内所有权重层的 KL 散度总和 和 Cost 总和
        # 论文公式: alpha = (Sum D * lambda) / Sum (n-1)
        # 我们将在后面算出 lambda，这里先算 Sum D 和 Sum (n-1)
        sum_D = 0.0
        sum_cost = 0.0
        total_elements = 0
        
        for p in params:
            total_elements += p.numel()
            # 只对权重(非bias)计算 KL
            D = get_KL_divergence_metric(p)
            n = p.shape[0] # output channels
            sum_D += D
            sum_cost += (n - 1)
        
        target_groups.append({
            "name": name,
            "params": params,
            "type": g_type,
            "elements_num": total_elements,
            "channel_num": out_channels,
            "sum_D": sum_D,      # 暂存 Sum D
            "sum_cost": sum_cost # 暂存 Sum (n-1)
        })
        
        for p in params:
            processed_params.add(p)
    from datasets.CIFAR100.models.resnet import BasicBlock as BasicBlock_CIFAR100
    from datasets.CIFAR100.models.resnet import BottleNeck as Bottleneck_CIFAR100
    from torchvision.models.resnet import BasicBlock, Bottleneck
    from exp.DCR_exp_imageNet import SequentialBasicBlock,SequentialBottleneck
    # 2.1 遍历 Block
    for name, module in model.named_modules():
        if isinstance(module, (BasicBlock, Bottleneck,BasicBlock_CIFAR100,Bottleneck_CIFAR100,SequentialBasicBlock,SequentialBottleneck)):
            block_params = []
            for sub_name,sub_module in module.named_modules():
                if isinstance(sub_module,(nn.Linear,nn.Conv2d)):
                    block_params.append(sub_module.weight)
            # 寻找 Block 最后一层的输出通道数
            out_channels = 0
            for m in module.modules():
                if isinstance(m, nn.Conv2d):
                    out_channels += m.out_channels
                elif isinstance(m, nn.Linear):
                    out_channels += m.weight.shape[0]
            
            add_group(name, block_params, "Block", out_channels)

    # 2.2 遍历剩余层
    for name, module in model.named_modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            layer_params = [p for p in module.parameters() if p.requires_grad]
            if isinstance(module, nn.Conv2d):
                c_out = module.out_channels
            else:
                c_out = module.weight.shape[0]
            
            add_group(name, layer_params, "Layer", c_out)

    print(f"Total groups identified: {len(target_groups)}")

    # 3. 幂迭代计算 Hessian 谱半径 (Lambda)
    results = []
    print("\nStarting Power Iteration & MGQ Calculation...")
    
    for group in target_groups:
        group_name = group['name']
        params_list = group['params']
        
        # 初始化随机向量 v
        v = [torch.randn_like(p) for p in params_list]
        v_norm = torch.sqrt(sum(torch.sum(vi ** 2) for vi in v))
        v = [vi / (v_norm + 1e-6) for vi in v]
        
        top_eigenvalue = 0.0
        
        # 幂迭代
        for i in range(num_iters):
            model.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            
            # 一阶导
            grads = torch.autograd.grad(
                loss, params_list, create_graph=True, retain_graph=True, allow_unused=True
            )
            grads = [g if g is not None else torch.zeros_like(p) for g, p in zip(grads, params_list)]
            
            # HVP
            gv_dot = sum(torch.sum(g * vi) for g, vi in zip(grads, v))
            hvp = torch.autograd.grad(
                gv_dot, params_list, retain_graph=True, allow_unused=True
            )
            hvp = [h if h is not None else torch.zeros_like(p) for h, p in zip(hvp, params_list)]
            
            # 更新 v 和 特征值
            hvp_norm = torch.sqrt(sum(torch.sum(hi ** 2) for hi in hvp))
            if hvp_norm.item() == 0:
                top_eigenvalue = 0.0
                break
            
            v = [hi / hvp_norm for hi in hvp]
            top_eigenvalue = hvp_norm.item()
            
        # 4. 计算最终的 MGQ Value (Alpha)
        # 论文公式 (7) & (8): alpha = (D * lambda) / (n - 1)
        # Block 公式: alpha = Sum(D_i * lambda_i) / Sum(n_i - 1)
        # 近似: lambda_i ≈ top_eigenvalue (假设 Block 整体敏感度一致)
        # alpha ≈ top_eigenvalue * (Sum D_i) / (Sum (n_i - 1))
        
        sum_D = group['sum_D']
        sum_cost = group['sum_cost']
        
        if sum_cost > 0:
            alpha = (top_eigenvalue * sum_D) / sum_cost
        else:
            alpha = 0.0 # 避免除零 (例如 1个 channel)

        results.append({
            "name": group_name,
            "hessain_value": top_eigenvalue,     # Lambda (Sensitivity)
            "KL": sum_D,                 # D (Distribution Difference)
            "MGQ_value": alpha,          # Alpha (Cost-Performance)
            "elements_num": group['elements_num'],
            "channel_num": group['channel_num']
        })
        
        print(f" -> {group_name}: Hessian={top_eigenvalue:.4f}, KL_sum={sum_D:.4f}, MGQ_alpha={alpha:.4f}")

    return results

def _extract_top_k(filename: str) -> int:
    """
    辅助函数：从文件名中提取 k 值 (例如 "mgq_top5_per_channel.json" -> 5)
    用于排序。
    """
    # 使用正则表达式查找 "top" 后面的数字
    import re
    match = re.search(r'top(\d+)', filename)
    if match:
        return int(match.group(1))
    return -1 # 如果没找到，排在最前面

# ==============================================================================
# 1. MGQ 批量量化函数
# ==============================================================================

def Quantize_models_MGQ(
    origin_model: nn.Module,
    config_dir: str,
    calib_loader: torch.utils.data.DataLoader,
    device: torch.device,
    max_cali_num: int = 1000
) -> List[str]:
    """
    MGQ 快速量化流程：
    1. 生成 Top 0 (全 Per-Tensor) 模型 -> 作为 Reference PT
    2. 生成 Top N (全 Per-Channel) 模型 -> 作为 Reference PC
    3. 中间模型 (Top 1 ~ N-1) 通过 run_reference 从上述两个模型组装，跳过校准。
    
    Args:
        origin_model: FP32 原始模型
        config_dir: 包含 mgq_top*.json 的目录 (同时也是模型保存目录)
        ...
        
    Returns:
        List[str]: 生成的模型路径列表
    """
    print(f"\n=== [Quantize_models_MGQ] 开始批量量化 (Dir: {config_dir}) ===")
    print("  > 策略: 生成首尾基准模型，中间模型通过参数复制(Assembly)快速生成。")
    
    # 1. 查找所有 MGQ 配置文件
    json_pattern = os.path.join(config_dir, "mgq_top*_per_channel.json")
    import glob
    config_files = glob.glob(json_pattern)
    
    if not config_files:
        print("  ❌ 未找到匹配 'mgq_top*_per_channel.json' 的配置文件。")
        return []

    # 2. 关键：按 k 值 (0, 1, 2...) 排序
    config_files.sort(key=lambda f: _extract_top_k(os.path.basename(f)))
    
    if len(config_files) < 2:
        print("  ⚠️ 配置数量少于2个，无法执行混合组装，将退化为普通逐个量化。")
        # 如果只有一个配置，就直接跑普通流程
        # ... (省略退化逻辑，直接按下文逻辑跑也没问题)

    generated_model_paths = []
    
    # 定义辅助函数：处理单个文件的完整量化
    def run_full_quantization(conf_path):
        fname = os.path.basename(conf_path)
        fstem = os.path.splitext(fname)[0]
        print(f"\n  >> [Reference Gen] 正在进行全量化校准: {fname}")
        path = QuantizeModels.quantize_and_save_model(
            model=origin_model,       
            output_name="_"+fstem,    
            config_path=conf_path,  
            save_path=config_dir,     
            calib_loader=calib_loader,
            device=device,
            max_cali_num=max_cali_num
        )
        return path

    # =================================================
    # A. 生成 Per-Tensor 基准 (Top 0)
    # =================================================
    config_pt_path = config_files[0]
    path_pt = run_full_quantization(config_pt_path)
    generated_model_paths.append(path_pt)
    
    # 加载到 CPU 作为参考
    print(f"  >> 加载 Per-Tensor 基准模型到内存...")
    ref_model_pt = torch.load(path_pt, map_location=device)

    # =================================================
    # B. 生成 Per-Channel 基准 (Top N)
    # =================================================
    config_pc_path = config_files[-1]
    path_pc = run_full_quantization(config_pc_path)
    generated_model_paths.append(path_pc)
    
    # 加载到 CPU 作为参考
    print(f"  >> 加载 Per-Channel 基准模型到内存...")
    ref_model_pc = torch.load(path_pc, map_location=device)

    # =================================================
    # C. 组装中间模型 (Top 1 ~ Top N-1)
    # =================================================
    intermediate_configs = config_files[1:-1]
    
    if intermediate_configs:
        print(f"\n  >> [Assembly Phase] 开始快速组装中间的 {len(intermediate_configs)} 个模型...")
        
        for conf_path in intermediate_configs:
            fname = os.path.basename(conf_path)
            k_val = _extract_top_k(fname)
            fstem = os.path.splitext(fname)[0]
            
            print(f"  >> [Assembling Top-{k_val}] Config: {fname}")
            
            try:
                # 1. 加载配置
                with open(conf_path, 'r') as f:
                    current_config = json.load(f)
                
                # 2. 初始化 Pipeline (传入原始模型结构)
                # 注意：这里不需要 max_cali_num，因为我们不跑校准
                pipeline = QuantizationPipeline(model=origin_model, config=current_config)
                
                # 3. 运行 Reference 模式 (参数复制)
                # 这会将 ref_model_pt 或 ref_model_pc 的参数复制到 pipeline.model 中
                assembled_model = pipeline.run_reference(
                    calib_loader=calib_loader, # 占位
                    model_per_tensor=ref_model_pt,
                    model_per_channel=ref_model_pc
                )
                
                # 4. 保存模型
                save_name = f"model_{fstem}.pth"
                full_save_path = os.path.join(config_dir, save_name)
                torch.save(assembled_model, full_save_path)
                
                generated_model_paths.append(full_save_path)
                print(f"     ✅ 组装并保存: {save_name}")
                
            except Exception as e:
                print(f"  ❌ 组装失败: {e}")
                import traceback
                traceback.print_exc()
    
    # 清理内存
    del ref_model_pt
    del ref_model_pc
    
    # 重新排序路径以符合 Top 0 -> Top N 的顺序 (因为我们先跑了头尾)
    generated_model_paths.sort(key=lambda f: _extract_top_k(os.path.basename(f)))

    print(f"\n=== ✅ 批量量化完成。共生成 {len(generated_model_paths)} 个模型。 ===")
    return generated_model_paths


# ==============================================================================
# 2. MGQ 批量评估函数
# ==============================================================================

def evaluate_models_MGQ(
    model_dir: str,
    device: torch.device,
    test_loader: torch.utils.data.DataLoader,
    max_val_num: int = 0
):
    """
    按照 Top 0 - Top N 的顺序，评估量化模型。
    输出结果包含 Acc, Loss 以及对应的 MGQ 分析指标 (Hessian, KL, etc.)。
    """
    print(f"\n=== [evaluate_models_MGQ] 开始批量评估 (Dir: {model_dir}) ===")
    
    # ---------------------------------------------------------
    # 1. 加载并排序 MGQ 分析报告
    # ---------------------------------------------------------
    report_path = os.path.join(model_dir, "mgq_analysis_report.json")
    sorted_report = []
    
    if os.path.exists(report_path):
        try:
            with open(report_path, 'r', encoding='utf-8') as f:
                raw_report = json.load(f)
            # 关键：必须按 MGQ_value 降序排序，以匹配 Config 生成时的 Top-K 逻辑
            sorted_report = sorted(raw_report, key=lambda x: x['MGQ_value'], reverse=True)
            print(f"  ✅ 已加载并排序 MGQ 分析报告 ({len(sorted_report)} blocks).")
        except Exception as e:
            print(f"  ⚠️ 警告: 加载 mgq_analysis_report.json 失败: {e}")
    else:
        print("  ⚠️ 警告: 未找到 mgq_analysis_report.json，将不显示详细指标。")

    # ---------------------------------------------------------
    # 2. 查找所有 MGQ 模型文件
    # ---------------------------------------------------------
    pth_pattern = os.path.join(model_dir, "model_mgq_top*_blocks_per_channel.pth")
    import glob
    model_files = glob.glob(pth_pattern)
    
    if not model_files:
        print("  ❌ 未找到匹配 'model_mgq_top*_blocks_per_channel.pth' 的模型文件。")
        return

    # 按 k 值排序 (0, 1, 2...)
    model_files.sort(key=lambda f: _extract_top_k(os.path.basename(f)))
    
    criterion = nn.CrossEntropyLoss()
    results = []

    # ---------------------------------------------------------
    # 3. 依次评估
    # ---------------------------------------------------------
    for model_path in model_files:
        filename = os.path.basename(model_path)
        k_val = _extract_top_k(filename)
        
        print(f"\n  >> [Evaluating Top-{k_val}] Model: {filename}")
        
        # 获取该 Top-K 步骤对应的 Block 信息
        # Top 0: 全 Per-Tensor，没有新增 Block
        # Top k (k>0): 第 k 个被变为 Per-Channel 的 Block 对应 sorted_report[k-1]
        block_info = None
        if k_val > 0 and k_val <= len(sorted_report):
            block_info = sorted_report[k_val - 1]
        
        try:
            # 加载模型
            model_eval = torch.load(model_path, map_location='cpu')
            model_eval.to(device)
            
            # 评估
            # 假设 QuantizeModels.evaluate_model 在上下文中可用
            from methods import QuantizeModels 
            loss, acc = QuantizeModels.evaluate_model(
                model_eval, 
                test_loader, 
                criterion, 
                device, 
                max_val_num=max_val_num
            )
            
            # 收集结果数据
            res_entry = {
                "k": k_val,
                "loss": loss,
                "acc": acc,
                # 默认空值
                "module_name": "N/A",
                "hessian": 0.0,
                "kl": 0.0,
                "mgq": 0.0,
                "elem": 0,
                "ch": 0
            }
            
            # 如果有 Block 信息，填充进去
            if k_val == 0:
                res_entry["module_name"] = "(Baseline: All Per-Tensor)"
            elif block_info:
                res_entry["module_name"] = block_info.get('name', 'Unknown')
                res_entry["hessian"] = block_info.get('hessain_value', 0.0)
                res_entry["kl"] = block_info.get('KL', 0.0)
                res_entry["mgq"] = block_info.get('MGQ_value', 0.0)
                res_entry["elem"] = block_info.get('elements_num', 0)
                res_entry["ch"] = block_info.get('channel_num', 0)
            
            results.append(res_entry)
            
            del model_eval
            torch.cuda.empty_cache()
            
        except Exception as e:
            print(f"  ❌ 评估失败: {e}")
            import traceback
            traceback.print_exc()
            results.append({"k": k_val, "loss": -1, "acc": -1, "module_name": "Error"})

    # ---------------------------------------------------------
    # 4. 格式化输出并保存 (宽表格)
    # ---------------------------------------------------------
    output_lines = []
    
    title = "📊 MGQ Mixed Granularity Quantization Results"
    header_sep = "=" * 145 # 增加宽度以适应新列
    
    # 定义列宽格式
    # K(6) | Name(30) | Loss(8) | Acc(8) | Hess(10) | KL(8) | MGQ(10) | Elem(10) | Ch(6)
    col_fmt = (
        "| {k:<5} | {name:<35} | {loss:<8} | {acc:<8} "
        "| {hess:<10} | {kl:<8} | {mgq:<10} | {elem:<10} | {ch:<6} |"
    )
    
    header = col_fmt.format(
        k="Top-K", name="Added Per-Channel Block", loss="Loss", acc="Acc(%)",
        hess="Hessian", kl="KL", mgq="MGQ(α)", elem="#Params", ch="#Ch"
    )
    line_sep = "-" * 145
    
    output_lines.append(header_sep)
    output_lines.append(title)
    output_lines.append(header_sep)
    output_lines.append(header)
    output_lines.append(line_sep)
    
    for res in results:
        loss_str = f"{res['loss']:.4f}" if res['loss'] != -1 else "ERR"
        acc_str = f"{res['acc']:.2f}" if res['acc'] != -1 else "ERR"
        
        # 格式化数值列
        if res['loss'] != -1 and res['k'] > 0:
            hess_str = f"{res['hessian']:.4f}"
            kl_str = f"{res['kl']:.4f}"
            mgq_str = f"{res['mgq']:.4f}"
            elem_str = f"{res['elem']}"
            ch_str = f"{res['ch']}"
        elif res['k'] == 0:
            # Top 0 没有指标
            hess_str = "-"
            kl_str = "-"
            mgq_str = "-"
            elem_str = "-"
            ch_str = "-"
        else:
            hess_str = "ERR"
            kl_str = "ERR"
            mgq_str = "ERR"
            elem_str = "ERR"
            ch_str = "ERR"

        line = col_fmt.format(
            k=res['k'],
            name=res.get('module_name', 'N/A'),
            loss=loss_str,
            acc=acc_str,
            hess=hess_str,
            kl=kl_str,
            mgq=mgq_str,
            elem=elem_str,
            ch=ch_str
        )
        output_lines.append(line)
    
    output_lines.append(header_sep)

    # 打印到控制台
    for line in output_lines:
        print(line)
        
    # 保存到文件
    result_path = os.path.join(model_dir, "mgq_evaluation_results.txt")
    try:
        with open(result_path, 'w', encoding='utf-8') as f:
            f.write("\n".join(output_lines) + "\n")
        print(f"\n✅ 结果已保存至: {result_path}")
    except Exception as e:
        print(f"❌ 保存结果文件失败: {e}")


# ==============================================================================
# 3. 总控流程函数
# ==============================================================================

def run_mgq_pipeline(
    model: nn.Module,
    test_loader: torch.utils.data.DataLoader,
    calib_loader: torch.utils.data.DataLoader,
    device: torch.device,
    output_dir: str,
    # 配置生成参数
    bits_w: int = 8,
    bits_a: int = 8,
    symmetric_w: bool = False,
    symmetric_a: bool = False,
    calib_w: str = 'min-max',
    calib_a: str = 'min-max',
    num_mgq_steps: int = -1,
    MGQ_value_path: str = None,
    # 运行时参数
    max_cali_num: int = 1000,
    max_val_num: int = 0
):
    """
    运行完整的 MGQ 实验流水线：
    1. 生成 Configs (0 -> N 层 Per-Channel)
    2. 批量量化 (Top 0 -> Top N)
    3. 批量评估 (Top 0 -> Top N)
    """
    
    # -------------------------------------------------
    # Step 1: 生成配置文件
    # -------------------------------------------------
    # 假设 generate_mgq_configs 已经在上下文中可用
    # from methods.generate_config import generate_mgq_configs
    
    print("\n>>> Step 1: Generating MGQ Configurations...")
    from methods import generate_config
    generate_config.generate_mgq_configs(
        model=model,
        dataloader=calib_loader, # 用于算 Hessian
        device=device,
        output_dir=output_dir,
        bits_w=bits_w,
        bits_a=bits_a,
        symmetric_w=symmetric_w,
        symmetric_a=symmetric_a,
        calib_w=calib_w,
        calib_a=calib_a,
        num_mgq_steps=num_mgq_steps,
        MGQ_value_path=MGQ_value_path
    )
    
    # # -------------------------------------------------
    # # Step 2: 批量量化
    # # -------------------------------------------------
    print("\n>>> Step 2: Quantizing Models (Top 0 -> Top N)...")
    Quantize_models_MGQ(
        origin_model=model,
        config_dir=output_dir,
        calib_loader=calib_loader, # 用于量化校准
        device=device,
        max_cali_num=max_cali_num
    )
    
    # -------------------------------------------------
    # Step 3: 批量评估
    # -------------------------------------------------
    print("\n>>> Step 3: Evaluating Models (Top 0 -> Top N)...")
    evaluate_models_MGQ(
        model_dir=output_dir,
        device=device,
        test_loader=test_loader,
        max_val_num=max_val_num
    )

    print(f"\n>>> 🎉 MGQ Pipeline Finished! Check results in: {output_dir}")