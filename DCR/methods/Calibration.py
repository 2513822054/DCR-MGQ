import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import optim
from torch.nn import Module
from torch.nn import functional as F
import copy
from typing import Dict, Any, Tuple, List
import torch.ao.quantization
from torch.nn.parameter import Parameter, UninitializedParameter
from tqdm import tqdm

class RangeGetters:
    """
    封装你将实现的范围校准方法。
    
    注意: 所有函数都应处理 'granularity' (per-tensor 或 per-channel)。
    - per-tensor: 返回 2 个标量 (min_range, max_range)
    - per-channel: 返回 2 个向量 (min_range, max_range)
    """
    def __init__(self,cali_name:str="min-max"):
        self.register(cali_name=cali_name)
    def register(self,cali_name:str):
        if cali_name == "min-max":
            self.cali_func = self.get_range_min_max
        elif cali_name == "min-mse":
            self.cali_func = self.get_range_min_mse
        elif cali_name == "ACIQ":
            self.cali_func = self.get_range_aciq
        elif cali_name == "TensorRT" or cali_name == "min-KL":
            self.cali_func = self.get_range_KLdivergence
        elif cali_name == "percentile":
            self.cali_func = self.get_range_percentile
        else:
            print(f"  > [Warnning] unknown weight calibration method: {cali_name}, set to default: min-max")
            self.cali_func = self.get_range_min_max
    def get(
        self,
        tensor: torch.Tensor, 
        n_bits: int, 
        symmetric: bool, 
        granularity: str, 
        fix_zero:bool,
        **kwargs
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.cali_func(tensor,n_bits,symmetric,granularity,fix_zero,**kwargs)
    @staticmethod
    def get_range_min_max(
        tensor: torch.Tensor, 
        n_bits: int, 
        symmetric: bool, 
        granularity: str, 
        fix_zero=bool,
        **kwargs
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        
        print(f"  > [STUB] 调用 get_range_min_max (粒度: {granularity})")
        
        if granularity == 'per-tensor':
            return torch.min(tensor), torch.max(tensor)
        
        elif granularity == 'per-channel':
            # 假设 Conv/Linear 权重 [out_ch, ...]
            # 展平除第0维 (out_channels) 之外的所有维度
            t = tensor.view(tensor.shape[0], -1)
            return torch.min(t, dim=1)[0], torch.max(t, dim=1)[0]
        
        else:
            raise ValueError(f"不支持的粒度: {granularity}")

    @staticmethod
    def get_range_min_mse(
        tensor: torch.Tensor, 
        n_bits: int, 
        symmetric: bool, 
        granularity: str, 
        fix_zero:bool,
        **kwargs
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        
        print(f"  > [STUB] 调用 get_range_min_mse (粒度: {granularity})")
        preQdata = tensor.clone().detach()
        device=preQdata.device
        #if preQdata.
        if granularity=="per-tensor":
            qmin = torch.min(preQdata).to(device).clone().unsqueeze(0)
            qmax = torch.max(preQdata).to(device).clone().unsqueeze(0)
            if preQdata.ndim==4:
                qmin=qmin.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
                qmax=qmax.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        else:
            qmin = torch.min(preQdata.flatten(start_dim=1),dim=1,keepdim=True)[0].to(device).clone()
            qmax = torch.max(preQdata.flatten(start_dim=1),dim=1,keepdim=True)[0].to(device).clone()
            if preQdata.ndim==4:
                qmin=qmin.unsqueeze(-1).unsqueeze(-1)
                qmax=qmax.unsqueeze(-1).unsqueeze(-1)
        k = torch.tensor(n_bits).to(device)
        k = 2**k-1
        k.requires_grad=False
        
        qmin,qmax = qmin.detach(),qmax.detach()
        qmin.requires_grad = qmax.requires_grad = True
        if fix_zero==False:
            optimizer = optim.SGD([qmin,qmax],lr=20)
        else:
            optimizer = optim.SGD([qmax],lr=20)
            qmin.requires_grad=False
            qmin.fill_(0)
        #print()
        best_loss = torch.tensor(float('inf'), device=device)
        first_loss = torch.tensor(float('inf'), device=device)
        best_qmin = qmin.clone().detach() # 存储最佳参数
        best_qmax = qmax.clone().detach() # 存储最佳参数
        patience = 10  # 在没有改善的情况下最多等待 10 个周期
        epochs_since_best = 0
        print(preQdata.shape)
        for i in range(5000):
                optimizer.zero_grad()
                qminMap = preQdata<=qmin
                qmaxMap = preQdata  >=qmax
                midMap = ~(qminMap|qmaxMap)
                #print(qmaxMap,qminMap)
                MSE = ( (qminMap*(qmin-preQdata))**2) + ((qmaxMap*(preQdata-qmax))**2) + ((((qmax-qmin)/k*midMap)**2)/12)
                # MSE = MSE/len(preQdata[0])
                # if granularity=="per-tensor":
                #     MSE = MSE/len(preQdata)
                num = MSE.numel()
                #print("????????????????????????????",MSE.shape,qmin.shape,qmax.shape)
                MSE = MSE.sum()/num
                if granularity=="per-channel":
                    MSE = MSE*preQdata.shape[0]
                # --- 优化：检查 NaN 和 Inf ---
                if torch.isnan(MSE) or torch.isinf(MSE):
                    print(f"  > [Min-MSE] 在 epoch {i} 出现 NaN/Inf，停止。")
                    break # 停止循环
                MSE.backward() 
                optimizer.step()
                # --- 优化：Early Stopping 逻辑 ---
                current_loss = MSE.detach()
                if i==0:
                    first_loss = MSE
                if current_loss < best_loss:
                    # 找到了更好的结果
                    best_loss = current_loss
                    best_qmin = qmin.clone().detach()
                    best_qmax = qmax.clone().detach()
                    epochs_since_best = 0
                else:
                    # 没有改善
                    epochs_since_best += 1
                
                if epochs_since_best >= patience:
                    print(f"  > [Min-MSE] 损失在 {patience} 个 epochs 内未改善，停止于 epoch {i},first_Loss:{first_loss},best_Loss:{best_loss},now_Loss:{current_loss}")
                    break
                # --- 优化结束 ---
                lastqmax=qmax.clone().detach()
                lastqmin=qmin.clone().detach()
                print("\033[1A\033[2K", end="")
                print("epoch:",i,"MSE:",MSE,"|",lastqmin[0],lastqmax[0],"|",preQdata.min(),preQdata.max(),"|",preQdata.device,"|",preQdata.shape,"|",granularity)
        #print("bestqminqmax:",best_qmin.shape,best_qmax.shape)
        return best_qmin.flatten(),best_qmax.flatten()
    


    @staticmethod
    def get_range_aciq(
        tensor: torch.Tensor, 
        n_bits: int, 
        symmetric: bool, 
        granularity: str, 
        fix_zero:bool,
        **kwargs
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        
        print(f"  > [STUB] 调用 get_range_aciq (粒度: {granularity})")
        # ---
        # ⬇️ 在这里实现你的 ACIQ 逻辑 ⬇️
        # ---
        preQdata = tensor.clone().detach()
        if granularity=="per-tensor":
            preQdata = preQdata.flatten().unsqueeze(0)
        else:
            preQdata = preQdata.flatten(start_dim=1)
        mean = torch.mean(preQdata,dim=1,keepdim=True)
        b = (torch.abs(preQdata-mean)).mean(dim=1,keepdim=True)
        if n_bits==4:
            alpha = 5.03*b
        elif n_bits==3: 
            alpha=3.89*b
        elif n_bits==2:
            alpha=2.83*b
        else:
            raise("ACIQ only support 2,3,4 bit quantization")
        qmax = mean+alpha
        qmin = mean-alpha
        #print(qmax[0],qmin[0],preQdata.flatten(start_dim=1).max(dim=1)[0][0],preQdata.flatten(start_dim=1).min(dim=1)[0][0],qmin.shape)
        return qmin,qmax
    
    @staticmethod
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
                qmin,qmax = RangeGetters.get_range_KLdivergence(data[nownum-512:nownum], n_bits, symmetric, granularity, fix_zero)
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
        KL_min_place = KL[:,256:].argmin(dim=1)+256           #only select from 256 to last, for avaiding extreme value of the first 256 values 
            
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
    
    @staticmethod
    def get_range_percentile(
        tensor: torch.Tensor, 
        n_bits: int, 
        symmetric: bool, 
        granularity: str, 
        fix_zero:bool,
        **kwargs
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        print(f"  > [STUB] 调用 get_range_percentilea (粒度: {granularity})")
        data = tensor.clone().detach()
        if granularity=="per-tensor":
            data = data.flatten().unsqueeze(0)
        else:
            data = data.reshape(data.size(0),-1)
        if len(data[0]) < 1000:
            return RangeGetters.get_range_min_max(tensor,n_bits,symmetric,granularity,fix_zero,**kwargs)
        if symmetric==True:
            data = data.abs()
        
        if granularity=="per-tensor" and len(data[0])>16777216:
            #return RangeGetters.get_range_min_max(tensor,n_bits,symmetric,granularity,fix_zero,**kwargs)
            device = data.device
            data_cpu = data.to("cpu").flatten()
            datamin = data_cpu.min()
            datamax = data_cpu.max()
            hist = torch.histc(data_cpu, bins=4096, min=datamin, max=datamax)
            edges = torch.linspace(datamin, datamax, 4096+1)
            hist = hist.to(device)
            edges = edges.to(device)
            def calc_quantile_from_hist(hist, edges, q):
                """
                hist : shape [B]，计数
                edges: shape [B+1]，每一段的 bin 边界
                q    : float, in [0,1]
                """
                # 累计数量
                cdf = torch.cumsum(hist, dim=0)
                total = cdf[-1]
                target = q * total
                # 找到第一个累计值 >= q * total 的 bin
                idx = torch.searchsorted(cdf, target)
                # 分位数落在这个 bin 内，因此可以返回 bin 的起始边界
                # 如果要更精确，可以在这个 bin 内插值
                if idx <= 0:
                    return edges[0]
                if idx >= len(hist):
                    return edges[-1]
                # 在 bin 内线性插值（更精确）
                cdf_prev = cdf[idx-1]
                cdf_curr = cdf[idx]
                ratio = (target - cdf_prev) / (cdf_curr - cdf_prev)
                left = edges[idx]
                right = edges[idx+1]
                return left + ratio * (right - left)
            qmax = calc_quantile_from_hist(hist,edges,0.999)
            if fix_zero==True:
                qmin = torch.zeros_like(qmax)
            else:
                qmin = calc_quantile_from_hist(hist,edges,0.001)
            return qmin,qmax
            
        print(data.shape)
        qmax = torch.quantile(data,q=0.999,dim=1)
        qmin = torch.quantile(data,q=0.001,dim=1)
        if fix_zero==True:
            qmin = torch.zeros_like(qmin).to(qmax.device)
        return qmin,qmax  
    