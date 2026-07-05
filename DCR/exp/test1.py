import sys,os
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.join(current_dir, '..')
if project_root not in sys.path:
    sys.path.append(project_root)
os.chdir(project_root) # ⬅️ 将当前工作目录更改为 DCR
import torch
from torch import nn
from torch import Tensor
from datasets.CIFAR100 import get_model,utils
from tools import generate_config
from torch.nn import functional as F


def get_range_KLdivergence(tensor: torch.Tensor, n_bits: int, symmetric: bool, granularity: str, fix_zero:bool):
    #if x_zero is for Relu activation
    #now only support 4bit quantization
    data = tensor.clone().detach()
    device = data.device
    if granularity=="per-channel" and data.shape[0]>512:
        print("channel's num is so many, we had to batch it!")
        qmin_list,qmax_list = [],[]
        channel_num = data.shape[0]
        nownum=512
        while 1:
            qmin,qmax = get_range_KLdivergence(data[nownum-512:nownum], n_bits, symmetric, granularity, fix_zero)
            qmin_list.append(qmin)
            qmax_list.append(qmax)
            if nownum>=channel_num:
                break
            nownum += 512
        qmin_list = torch.cat(qmin_list,dim=0).to(device)
        qmax_list = torch.cat(qmax_list,dim=0).to(device)
        return qmin_list,qmax_list
    #If it is per tensor quantization, the entire tensor is treated as a channel
    if granularity=="per-tensor":
        data = data.flatten().unsqueeze(0)
    else:
        data = data.reshape(data.size(0),-1)
    #now data's shape is N*X
    mid = (data.max(dim=1)[0] + data.min(dim=1)[0])/2
    device = data.device
    #生成直方图
    all_hists = []
    all_max = []
    for i in range(data.shape[0]):
        row_data = data[i, :].clone().detach()
        row_mid = mid[i]
        if fix_zero == True:
            #If it is the activation quantization of Relu, remove all negative numbers because they do not affect the quantization error
            mask = row_data>=0
            row_data = row_data[mask]
        elif symmetric==False:
            #In weight asymmetric Quantization, bias the origin data
            row_data -= row_mid
            row_data = row_data.abs()
        else:
            row_data = row_data.abs()
        # --- 1. 确定当前行的统计边界 ---
        max_val = row_data.max()
        all_max.append(max_val)
        row_data_cpu = row_data.to("cpu")
        all_hists.append(torch.histc(row_data_cpu,2048,0.0,max_val.to("cpu")))
        del row_data
    del data
    all_hists = torch.stack(all_hists,dim=0).to(device)
    all_max = torch.stack(all_max,dim=0).to(device)
    #now all_hists's shape is C*2048
    
    Ps = all_hists.unsqueeze(1)
    Ps = Ps.repeat(1, 2048, 1)
    # now Ps's shape is C*2048*2048
    
    #Here is to simulate each truncated value by adding all truncated values to the bin of the truncated value
    mask = torch.triu(torch.ones(2048, 2048, device=device)).bool()
    mask = mask.unsqueeze(0)            #now mask's shape is 1*2048*2048, an upper triangular matrix
    #print(Ps.shape,mask.shape)
    sum_tail = (Ps * mask).sum(dim=2)   # shape: [N]
    Ps = Ps*(~mask)
    Ps[:,range(2048), range(2048)] = sum_tail
    
    #Construct a set Qs of quantized distributions Q for each channel
    # Ps = Ps.unsqueeze(0)             #now Ps's shape is 1*2048*2048
    Qs = torch.zeros(Ps.shape[0],2048, 2048, device=device)
    for i in range(0,2048):
        #Why is Ps first mapped to 4 bins instead of the 8 corresponding to 4-bit quantization? Because we had an ABS operation earlier, and we can see from the TensorRT official documentation that 8-bit quantization is also mapped to 128 bins instead of 256
        if fix_zero==True:
            level = 16
        else:
            level = 8
        Qs[:,i:i+1,:i+1] = F.interpolate(F.interpolate(Ps[:,i:i+1,:i+1], size=level, mode='linear'),size=i+1,mode='linear')
    
    #Construct a set Qs of quantized distributions Q for each channel
    Ps += 1
    Ps = Ps/Ps.sum(dim=2,keepdim=True)
    Qs += 1
    Qs = Qs/Qs.sum(dim=2,keepdim=True)
    
    #print(Ps.device,Qs.device)
    
    #Calculate the KL divergence of each channel
    KL = F.kl_div(Ps.log(),Qs,reduction="none")
    KL = KL.sum(dim=2)
    KL_min_place = KL[:,256:].argmin(dim=1)+256           #only select from 8 to last, for avaiding extreme value of the first eight values 
        
    if fix_zero==True:
        range_max = mid+(KL_min_place/2048.0)*all_max
        range_min = torch.zeros_like(range_max)
    elif symmetric==False:
        range_min = mid-(KL_min_place/2048.0)*all_max
        range_max = mid+(KL_min_place/2048.0)*all_max
    else:
        range_min = -(KL_min_place/2048.0)*all_max
        range_max = (KL_min_place/2048.0)*all_max
    return range_min,range_max

device = "cuda:0"
weight = torch.load("/media/h3c/users/huanghepeng/DCR/models/CIFAR100/vgg13/test/weight.pth").to(device)
weight = torch.randn(64,27).to(device)
result = get_range_KLdivergence(weight, 4, False, "per-channel", False)
weight = weight.reshape(weight.size(0),-1)
print(result)
print(result[0].shape,result[1].shape)
print((weight.max(dim=1)[0]-weight.min(dim=1)[0]).shape)
print((result[1]-result[0])/(weight.max(dim=1)[0]-weight.min(dim=1)[0]))
print(result[0][0],result[1][0])