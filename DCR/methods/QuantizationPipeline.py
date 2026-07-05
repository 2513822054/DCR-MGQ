import torch
import torch.nn as nn
import torch.nn.functional as F
import copy
from typing import Dict, Any, Tuple, List
import torch.ao.quantization
from tqdm import tqdm
import os,sys
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.join(current_dir, '..')
if project_root not in sys.path:
    sys.path.append(project_root)
os.chdir(project_root) # ⬅️ 将当前工作目录更改为 DCR
from methods import Calibration
import torchvision
# ==============================================================================
# 1. 核心量化辅助函数
# ==============================================================================

def get_s_z(
    min_range: torch.Tensor, 
    max_range: torch.Tensor, 
    n_bits: int, 
    symmetric: bool
) -> Tuple[torch.Tensor, torch.Tensor, int, int]:
    """
    根据 min/max 范围、位数和对称性计算 scale 和 zero_point。
    
    返回: (scale, zero_point, qmin, qmax)
    """
    
    if symmetric:
        # 对称量化
        qmin = -2**(n_bits - 1)
        qmax = 2**(n_bits - 1) - 1
        # 确保范围是关于0对称的
        abs_max = torch.max(torch.abs(min_range), torch.abs(max_range))
        scale = (2 * abs_max) / (qmax - qmin)
        zero_point = torch.zeros_like(scale)
    else:
        # 非对称量化
        qmin = 0
        qmax = 2**n_bits - 1
        scale = (max_range - min_range) / (qmax - qmin)
        
        # 处理全零张量 (scale 为 0)
        scale = torch.where(scale == 0, 1.0, scale)
        
        # 计算 zero_point
        zero_point = qmin - torch.round(min_range / scale)
        # 确保 zero_point 在 [qmin, qmax] 范围内
        zero_point = torch.clamp(zero_point, qmin, qmax)

    return scale, zero_point, qmin, qmax


def quantize(
    tensor: torch.Tensor, 
    scale: torch.Tensor, 
    zero_point: torch.Tensor, 
    qmin: int, 
    qmax: int
) -> torch.Tensor:
    """仿射量化 (Quantize)"""
    return torch.clamp(torch.round(tensor / scale + zero_point), qmin, qmax)


def dequantize(
    tensor_q: torch.Tensor, 
    scale: torch.Tensor, 
    zero_point: torch.Tensor
) -> torch.Tensor:
    """仿射反量化 (Dequantize)"""
    return (tensor_q - zero_point) * scale


def _reshape_qparams(
    s: torch.Tensor, 
    z: torch.Tensor, 
    w_shape: torch.Size, 
    granularity: str, 
    layer_type: str
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    根据量化粒度 (per-channel) 重塑 scale 和 zero_point 以便广播。
    """
    if granularity == 'per-tensor' or s.numel() == 1:
        return s, z
    
    # 确保 s 和 z 是 1D 向量
    s = s.view(-1)
    z = z.view(-1)
    
    if layer_type == 'Conv2d':
        # 权重形状: [out_ch, in_ch, k, k] -> qparam 形状: [out_ch, 1, 1, 1]
        return s.view(-1, 1, 1, 1), z.view(-1, 1, 1, 1)
    elif layer_type == 'Linear':
        # 权重形状: [out_features, in_features] -> qparam 形状: [out_features, 1]
        return s.view(-1, 1), z.view(-1, 1)
    else:
        raise ValueError(f"不支持的 per-channel 量化层类型: {layer_type}")


def _set_module(model: nn.Module, name: str, new_module: nn.Module):
    """
    辅助函数：按名称 (e.g., 'conv2_x.0.residual_function.0') 替换子模块。
    """
    parts = name.split('.')
    parent = model
    for part in parts[:-1]:
        # 逐层深入
        parent = getattr(parent, part)
    # 设置最后一层
    setattr(parent, parts[-1], new_module)


# ==============================================================================
# 2. 自定义 QReLU 模块
# ==============================================================================

class QReLU(nn.Module):
    """
    量化的ReLU模块。它存储激活的 s 和 z，
    并在 forward 中执行 伪量化 -> ReLU。
    """
    def __init__(self, scale: torch.Tensor, zero_point: torch.Tensor, qmin: int, qmax: int):
        super().__init__()
        # 注册为 buffer，这样它们会随 model.to(device) 一起移动，并被 state_dict 保存
        self.register_buffer('scale', scale)
        self.register_buffer('zero_point', zero_point)
        self.qmin = qmin
        self.qmax = qmax

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 1. 伪量化 (Quantize -> Dequantize)
        x_q = quantize(x, self.scale, self.zero_point, self.qmin, self.qmax)
        x_dq = dequantize(x_q, self.scale, self.zero_point)
        
        # 2. 应用 ReLU
        # (正如我们讨论的, 顺序是 max(0, Dequant(Quant(X))))
        return F.relu(x_dq)

    def __repr__(self):
        return f"QReLU(scale={self.scale.item():.4f}, zero_point={self.zero_point.item():.4f}, bits={self.qmax.bit_length()})"

# ==============================================================================
# 4. 伪量化管线 (Pipeline)
# ==============================================================================
    
class QuantizationPipeline:
    def __init__(self, model: nn.Module, config: Dict[str, Any],max_cali_num=1000):
        """
        初始化
        
        Args:
            model (nn.Module): 待量化的原始模型
            config (Dict[str, Any]): 量化配置文件 (来自你上一个问题的脚本)
        """
        # 1. 深度拷贝模型，确保不影响原始模型
        print("Step 0: 正在深度拷贝模型...")
        self.model = copy.deepcopy(model)
        self.config = config
        self.max_cali_num = max_cali_num

    def run(self, calib_loader: torch.utils.data.DataLoader) -> nn.Module:
        """
        执行完整的伪量化流程。
        
        Args:
            calib_loader: 用于激活校准的数据加载器
            
        Returns:
            nn.Module: 伪量化后的模型
        """
        print("\n--- 开始伪量化流程 ---")
        
        
        # 步骤 1: 融合 BatchNorm
        self.fuse_bn()
        
        # 步骤 2: 量化权重
        self.quantize_weights()
        
        # 步骤 3: 量化激活
        self.quantize_activations(calib_loader,max_cali_num=self.max_cali_num)
        
        print("\n--- ✅ 伪量化流程全部完成 ---")
        return self.model

    def fuse_bn(self):
        """
        步骤 1: 将所有 BN 层融合到前置的 Conv/Linear 层。
        使用 PyTorch 官方 API。
        """
        print("\nStep 1: 正在融合 BatchNorm (BN) 层...")
        self.model.eval()
        
        modules_to_fuse = []
        
        # 遍历所有命名模块
        for name, module in self.model.named_modules():
            # 寻找 nn.Sequential 块，因为融合API主要在 Sequential 内部工作
            if isinstance(module, nn.Sequential):
                prev_name = None
                prev_module_type = None
                
                # 遍历 Sequential 的子模块
                for child_name, child_module in module.named_children():
                    current_full_name = f"{name}.{child_name}" if name else child_name
                    current_module_type = type(child_module)
                    
                    if prev_name is not None:
                        # 检查 (Conv, BN) 或 (Linear, BN) 对
                        if (prev_module_type in [nn.Conv2d, nn.Linear] and 
                            current_module_type in [nn.BatchNorm2d, nn.BatchNorm1d]):
                            
                            # 确保前一个层在我们的量化配置中
                            if prev_name in self.config:
                                modules_to_fuse.append([prev_name, current_full_name])
                    
                    prev_name = current_full_name
                    prev_module_type = current_module_type
            #elif isinstance(module,torchvision.models.resnet.Bottleneck):
                
        
        if modules_to_fuse:
            print(f"  > 找到了 {len(modules_to_fuse)} 对 (Conv/Linear, BN) 进行融合。")
            torch.ao.quantization.fuse_modules(self.model, modules_to_fuse, inplace=True)
            print("  > 融合完成。")
        else:
            print("  > 未找到可融合的 (Conv/Linear, BN) 对。")

    def quantize_weights(self):
        """
        步骤 2: 遍历配置，对所有 Conv 和 Linear 层的权重执行伪量化。
        """
        print("\nStep 2: 正在量化权重 (Weights)...")
        
        # 获取模型所有模块的字典，方便按名称查找
        modules_dict = dict(self.model.named_modules())
        
        for name, layer_config in self.config.items():
            # 只处理配置中带 'weight' 的层 (即 Conv 和 Linear)
            if 'weight' not in layer_config:
                continue
                
            if not layer_config.get('quantize', False):
                print(f"  > 跳过层 (quantize=False): {name}")
                continue

            print(f"  * 正在处理: {name}")
            
            w_cfg = layer_config['weight']
            module = modules_dict[name]
            weight = module.weight.data
            
            # 1. 获取校准方法
            calib_method = w_cfg['calibration_method']
            range_getter = Calibration.RangeGetters(calib_method)
            
            # 2. 调用存根函数获取 (min_range, max_range)
            min_range, max_range = range_getter.get(
                tensor=weight,
                n_bits=w_cfg['n_bits'],
                symmetric=w_cfg['symmetric'],
                granularity=w_cfg['granularity'],
                fix_zero=False,
                # 你可以在此传入额外参数 (e.g., kwargs={'percentile': 99.9})
            )
            
            # 3. 计算 S 和 Z
            s, z, qmin, qmax = get_s_z(
                min_range, 
                max_range, 
                w_cfg['n_bits'], 
                w_cfg['symmetric']
            )
            
            # 4. (重要) 根据粒度重塑 S 和 Z
            s, z = _reshape_qparams(
                s, z, 
                weight.shape, 
                w_cfg['granularity'], 
                layer_config['type']
            )
            # 5. 执行伪量化并替换权重
            w_q = quantize(weight, s, z, qmin, qmax)
            w_dq = dequantize(w_q, s, z)
            module.weight.data = w_dq
            
        print("  > 权重伪量化完成。")

    def quantize_activations(self, calib_loader: torch.utils.data.DataLoader,max_cali_num=1000):
        """
        步骤 3: 使用校准数据集和 Hook 量化激活 (仅限ReLU)。
        """
        print("\nStep 3: 正在量化激活 (Activations - ReLU)...")
        self.model.eval()
        
        # 1. 准备 Hook
        collector = {}  # 存储 { 'layer_name': [batch_data_1, batch_data_2, ...] }
        hooks = []      # 存储 hook 句柄
        
        def create_relu_hook(name: str):
            """创建一个捕获 ReLU 输入的 Hook"""
            def hook_fn(module, input_data, output_data):
                # input_data 是一个元组，我们取第一个元素
                if name not in collector: 
                    collector[name] = []
                collector[name].append(input_data[0].detach().to("cpu"))
            return hook_fn

        print("  > 正在注册 Hooks...")
        for name, module in self.model.named_modules():
            # 只 hook 在配置中且类型为 ReLU/ReLU6 的模块
            if name in self.config and self.config[name]['type'] in ['ReLU', 'ReLU6']:
                if self.config[name].get('quantize', False):
                    hook = module.register_forward_hook(create_relu_hook(name))
                    hooks.append(hook)
        
        if not hooks:
            print("  > 未找到需要量化的 ReLU 层，跳过激活量化。")
            return

        print(f"  > 已注册 {len(hooks)} 个 ReLU Hooks。")

        # 2. 运行校准
        print(f"  > 正在运行校准 (共 {len(calib_loader)} 批数据)...")
        device = next(self.model.parameters()).device # 获取模型当前设备 (应该是CPU)
        
        with torch.no_grad():
            num=0
            for data, _ in tqdm(calib_loader, desc="Calibration"):
                num += calib_loader.batch_size
                self.model(data.to(device))
                if num>max_cali_num:
                    break
        
        # 3. 移除 Hooks
        for h in hooks:
            h.remove()
        print("  > 校准完成，Hooks 已移除。")

        # 4. 处理数据并替换模块
        print("  > 正在计算 S/Z 并替换 ReLU 模块...")
        
        modules_to_replace = {}
        for name, data_list in collector.items():
            if not data_list:
                print(f"  > 警告: 层 {name} 未收集到数据。")
                continue
                
            # 将所有批次数据合并为一个大张量
            # print(name)
            # for tensor in data_list:
            #     print(tensor.shape)
                
            all_data = torch.cat(data_list, dim=0).to(device)
            if all_data.numel()>1000*64*224*224/5:
                print("瘦身前大小：",all_data.numel())
                all_data = resample_tensor_from_histogram(all_data, all_data.numel()/(1000*64*224*224/5), bins=1024)
                print("瘦身后大小：",all_data.numel())
            a_cfg = self.config[name]['activation']
            
            # 1. 获取校准方法
            calib_method = a_cfg['calibration_method']
            range_getter = Calibration.RangeGetters(calib_method)
            
            # 2. 调用存根获取 (min_range, max_range)
            min_range, max_range = range_getter.get(
                tensor=all_data,
                n_bits=a_cfg['n_bits'],
                symmetric=a_cfg['symmetric'],
                granularity=a_cfg['granularity'], # 激活通常是 per-tensor
                fix_zero=True
            )
            del all_data
            
            # 3. (关键) 按要求，ReLU 的 min_range 固定为 0
            min_range.fill_(0.0) 
            # 确保 max_range 至少大于0
            max_range = torch.max(max_range, torch.tensor(1e-5))

            # 4. 计算 S 和 Z
            # 既然 min_range=0, 强制使用非对称量化 (symmetric=False)
            s, z, qmin, qmax = get_s_z(
                min_range, 
                max_range, 
                a_cfg['n_bits'], 
                symmetric=False 
            )
            
            # 5. 创建新的 QReLU 模块
            modules_to_replace[name] = QReLU(s, z, qmin, qmax)
        
        # 5. 真正执行替换
        for name, new_module in modules_to_replace.items():
            _set_module(self.model, name, new_module)
            print(f"  > 已替换: {name} -> {new_module}")
            
        print("  > 激活量化完成。")

    def run_reference(
        self, 
        calib_loader: torch.utils.data.DataLoader, # 保持接口一致性，虽然这里不一定用到
        model_per_tensor: nn.Module, 
        model_per_channel: nn.Module
    ) -> nn.Module:
        """
        使用预先量化好的参考模型 (Per-Tensor 和 Per-Channel) 来快速构建当前 Config 的混合模型。
        直接复制对应层的参数和量化模块，跳过校准过程。
        
        Args:
            calib_loader: 仅用于接口占位。
            model_per_tensor: 所有的权重层均为 Per-Tensor 量化的模型。
            model_per_channel: 所有的权重层均为 Per-Channel 量化的模型。
        """
        print("\n--- 开始 Reference 混合量化流程 (Fast MGQ) ---")
        
        # 1. 融合 BN (结构对齐)
        # 必须先执行融合，因为输入的参考模型通常已经是融合过的
        # 我们的 self.model 此时还是未融合的 FP32 模型
        self.fuse_bn() 
        
        # 获取两个参考模型的模块字典，方便按名称查找
        modules_pt = dict(model_per_tensor.named_modules())
        modules_pc = dict(model_per_channel.named_modules())
        
        print("Step 2: 正在根据 Config 从参考模型复制参数...")
        
        # 2. 遍历 Config，逐层复制
        for name, layer_config in self.config.items():
            
            # A. 处理权重层 (Conv2d, Linear)
            if 'weight' in layer_config:
                if not layer_config.get('quantize', False):
                    continue
                
                granularity = layer_config['weight']['granularity']
                
                # 决定从哪个模型复制
                if granularity == 'per-tensor':
                    source_module = modules_pt[name]
                    # print(f"  -> Layer {name}: Copying from Per-Tensor Model")
                else: # per-channel
                    source_module = modules_pc[name]
                    # print(f"  -> Layer {name}: Copying from Per-Channel Model")
                
                # 替换当前模型的对应模块
                # 注意：我们要深度拷贝，防止修改源模型
                new_module = copy.deepcopy(source_module)
                _set_module(self.model, name, new_module)
                
            # B. 处理激活层 (QReLU)
            # 根据需求：ReLU 直接从 model_per_tensor 获取
            elif layer_config.get('type') in ['ReLU', 'ReLU6']:
                if not layer_config.get('quantize', False):
                    continue
                    
                # 直接从 Per-Tensor 模型获取 QReLU
                source_module = modules_pc[name]
                
                # 检查源模块是否真的是 QReLU (防御性编程)
                if isinstance(source_module, QReLU):
                    new_module = copy.deepcopy(source_module)
                    _set_module(self.model, name, new_module)
                    # print(f"  -> Act {name}: Copying QReLU from Per-Tensor Model")
                else:
                    print(f"  Warning: {name} in reference model is not QReLU, skipping replacement.")

        print("\n--- ✅ Reference 混合模型构建完成 ---")
        return self.model

# ==============================================================================
# 3. 主执行流程 (Main Execution)
# ==============================================================================
def resample_tensor_from_histogram(input_tensor, d, bins=1024):
    """
    通过直方图统计对超大 Tensor 进行"瘦身"重采样。
    
    参数:
        input_tensor (torch.Tensor): 原始的大型 Tensor，可以是任意形状。
        d (int): 瘦身比例因子（除数）。新 Tensor 的数量约为原数量的 1/d。
        bins (int): 直方图的 bin 数量，默认为 1024。
        
    返回:
        torch.Tensor: 一维的 Tensor B，包含了重采样后的数据。
    """
    # 确保不计算梯度，节省大量内存和计算资源
    with torch.no_grad():
        # 1. 展平 Tensor (逻辑上的，不一定需要物理拷贝) 并计算直方图
        # 注意：torch.histogram 会自动处理 input_tensor，不需要显式 flatten，
        # 但为了确保兼容性和明确性，input_tensor 最好是浮点型。
        if not input_tensor.is_floating_point():
            input_tensor = input_tensor.float()
        device = input_tensor.device
        # 计算直方图
        # hist: 每个 bin 中的元素数量
        # bin_edges: bin 的边界，长度为 bins + 1
        hist, bin_edges = torch.histogram(input_tensor.to("cpu"), bins=bins)
        
        # 2. 将直方图的每个 bin 元素除以 d (向下取整)
        # new_counts 表示我们在每个 bin 区间内需要生成多少个新元素
        new_counts = torch.div(hist, d, rounding_mode='floor').long()
        
        # 3. 变回 Tensor B
        # 我们将生成一系列小的 tensor，最后拼接起来
        generated_parts = []
        
        # 为了加速循环，将数据移到 CPU 处理循环逻辑（生成小 tensor），
        # 或者是直接在原设备生成。
        # 对于 1024 次循环，Python 的开销可以忽略不计。
        # 我们选择在与 input_tensor 相同的设备上生成，以利用并行性（如果是 GPU）。
        bin_edges = bin_edges.to(device)
        new_counts = new_counts.to(device)
        
        for i in range(bins):
            count = new_counts[i].item()
            
            if count > 0:
                start = bin_edges[i]
                end = bin_edges[i+1]
                
                # 规则：在区间 [start, end] 内生成 count 个等距元素
                # torch.linspace 包含 start 和 end
                # 如果 count 为 1，它将返回 start (或者 end，取决于具体实现，通常是 start)
                part = torch.linspace(start, end, steps=count, device=device)
                generated_parts.append(part)
        
        # 4. 拼接所有部分
        if generated_parts:
            tensor_b = torch.cat(generated_parts)
        else:
            # 如果 d 太大导致所有 count 都是 0，返回空 tensor
            tensor_b = torch.tensor([], device=device)
            
        return tensor_b.to(device)
if __name__ == "__main__":
    
    pass