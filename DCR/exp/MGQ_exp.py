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
#from models.imageNet.get_model import get_model as get_model_imageNet
from datasets.imageNet import getdata as getdata_imageNet
from datasets.imageNet.get_model import get_model as get_model_imageNet

def MGQ_test_onemodel(model,test_loader,cali_loader,device,output_dir):
    from methods import MGQ
    MGQ.run_mgq_pipeline(model, test_loader,cali_loader,device,
        bits_w = 4,bits_a = 8,symmetric_w = False,symmetric_a = False,calib_w = 'min-max',calib_a = 'min-max',num_mgq_steps = -1,MGQ_value_path = os.path.join(output_dir,"MGQ_minmax/mgq_analysis_report.json"),max_cali_num = 1000,max_val_num = 5000,
        output_dir=os.path.join(output_dir,"MGQ_minmax"))
    # MGQ.run_mgq_pipeline(model, test_loader,cali_loader,device,
    #     bits_w = 4,bits_a = 8,symmetric_w = False,symmetric_a = False,calib_w = 'min-mse',calib_a = 'min-max',num_mgq_steps = -1,MGQ_value_path = os.path.join(output_dir,"MGQ_minmax/mgq_analysis_report.json"),max_cali_num = 1000,max_val_num = 2500,
    #     output_dir=os.path.join(output_dir,"MGQ_minmse1"))
    # MGQ.run_mgq_pipeline(model, test_loader,cali_loader,device,
    #     bits_w = 4,bits_a = 4,symmetric_w = False,symmetric_a = False,calib_w = 'percentile',calib_a = 'percentile',num_mgq_steps = -1,MGQ_value_path = os.path.join(output_dir,"MGQ_minmax/mgq_analysis_report.json"),max_cali_num = 1000,max_val_num = 5000,
    #     output_dir=os.path.join(output_dir,"MGQ_percentile"))
    # MGQ.run_mgq_pipeline(model, test_loader,cali_loader,device,
    #     bits_w = 4,bits_a = 4,symmetric_w = False,symmetric_a = False,calib_w = 'min-KL',calib_a = 'min-KL',num_mgq_steps = -1,MGQ_value_path = os.path.join(output_dir,"MGQ_minmax/mgq_analysis_report.json"),max_cali_num = 1000,max_val_num = 5000,
    #     output_dir=os.path.join(output_dir,"MGQ_minKL"))
    # MGQ.run_mgq_pipeline(model, test_loader,cali_loader,device,
    #     bits_w = 4,bits_a = 4,symmetric_w = False,symmetric_a = False,calib_w = 'ACIQ',calib_a = 'ACIQ',num_mgq_steps = -1,MGQ_value_path = os.path.join(output_dir,"MGQ_minmax/mgq_analysis_report.json"),max_cali_num = 1000,max_val_num = 5000,
    #     output_dir=os.path.join(output_dir,"MGQ_ACIQ"))

def MGQ_test_all_CIFAR100(test_loader,cali_loader,device):

    model = get_model_CIFAR100("resnet18").to(device)
    MGQ_test_onemodel(model,test_loader,cali_loader,device,"/media/h3c/users/huanghepeng/DCR/models/CIFAR100/resnet18/")
    
    model = get_model_CIFAR100("vgg13").to(device)
    MGQ_test_onemodel(model,test_loader,cali_loader,device,"/media/h3c/users/huanghepeng/DCR/models/CIFAR100/vgg13/")
    
    model = get_model_CIFAR100("resnet50").to(device)
    MGQ_test_onemodel(model,test_loader,cali_loader,device,"/media/h3c/users/huanghepeng/DCR/models/CIFAR100/resnet50/")

    model = get_model_CIFAR100("vgg16").to(device)
    MGQ_test_onemodel(model,test_loader,cali_loader,device,"/media/h3c/users/huanghepeng/DCR/models/CIFAR100/vgg16/")

    model = get_model_CIFAR100("vgg19").to(device)
    MGQ_test_onemodel(model,test_loader,cali_loader,device,"/media/h3c/users/huanghepeng/DCR/models/CIFAR100/vgg19/")
    
    model = get_model_CIFAR100("resnet101").to(device)
    MGQ_test_onemodel(model,test_loader,cali_loader,device,"/media/h3c/users/huanghepeng/DCR/models/CIFAR100/resnet101/")
    
    model = get_model_CIFAR100("resnet152").to(device)
    MGQ_test_onemodel(model,test_loader,cali_loader,device,"/media/h3c/users/huanghepeng/DCR/models/CIFAR100/resnet152/")
    
    model = get_model_CIFAR100("resnet34").to(device)
    MGQ_test_onemodel(model,test_loader,cali_loader,device,"/media/h3c/users/huanghepeng/DCR/models/CIFAR100/resnet34/")
    
    model = get_model_CIFAR100("mobilenet").to(device)
    MGQ_test_onemodel(model,test_loader,cali_loader,device,"/media/h3c/users/huanghepeng/DCR/models/CIFAR100/mobileNet/")
    
def MGQ_test_all_imageNet(test_loader,cali_loader,device):
    from exp import DCR_exp_imageNet
    # model = get_model_imageNet("resnet18").to(device)
    # model = DCR_exp_imageNet.replace_resnet_blocks_with_sequential(model)
    # #print(model)
    # MGQ_test_onemodel(model,test_loader,cali_loader,device,"/media/h3c/users/huanghepeng/DCR/models/imageNet/resnet18/")
    
    # model = get_model_imageNet("vgg19").to(device)
    # model = DCR_exp_imageNet.replace_resnet_blocks_with_sequential(model)
    # MGQ_test_onemodel(model,test_loader,cali_loader,device,"/media/h3c/users/huanghepeng/DCR/models/imageNet/vgg19/")   
    
    # model = get_model_imageNet("vgg16").to(device)
    # model = DCR_exp_imageNet.replace_resnet_blocks_with_sequential(model)
    # MGQ_test_onemodel(model,test_loader,cali_loader,device,"/media/h3c/users/huanghepeng/DCR/models/imageNet/vgg16/") 

    # model = get_model_imageNet("resnet50").to(device)
    # model = DCR_exp_imageNet.replace_resnet_blocks_with_sequential(model)
    # MGQ_test_onemodel(model,test_loader,cali_loader,device,"/media/h3c/users/huanghepeng/DCR/models/imageNet/resnet50/")
    
    # model = get_model_imageNet("mobilenet_v2").to(device)
    # model = DCR_exp_imageNet.replace_resnet_blocks_with_sequential(model)
    # MGQ_test_onemodel(model,test_loader,cali_loader,device,"/media/h3c/users/huanghepeng/DCR/models/imageNet/mobilenetv2/")
    
    # model = get_model_imageNet("mobilenet_v3_large").to(device)
    # model = DCR_exp_imageNet.replace_resnet_blocks_with_sequential(model)
    # MGQ_test_onemodel(model,test_loader,cali_loader,device,"/media/h3c/users/huanghepeng/DCR/models/imageNet/mobilenetv3/")
    
    # model = get_model_imageNet("resnet152").to(device)
    # model = DCR_exp_imageNet.replace_resnet_blocks_with_sequential(model)
    # MGQ_test_onemodel(model,test_loader,cali_loader,device,"/media/h3c/users/huanghepeng/DCR/models/imageNet/resnet152/")
    
    # model = get_model_imageNet("resnet34").to(device)
    # model = DCR_exp_imageNet.replace_resnet_blocks_with_sequential(model)
    # MGQ_test_onemodel(model,test_loader,cali_loader,device,"/media/h3c/users/huanghepeng/DCR/models/imageNet/resnet34/")
    
    # model = get_model_imageNet("vgg13").to(device)
    # model = DCR_exp_imageNet.replace_resnet_blocks_with_sequential(model)
    # MGQ_test_onemodel(model,test_loader,cali_loader,device,"/media/h3c/users/huanghepeng/DCR/models/imageNet/vgg13/")
    
    model = get_model_imageNet("resnet101").to(device)
    model = DCR_exp_imageNet.replace_resnet_blocks_with_sequential(model)
    MGQ_test_onemodel(model,test_loader,cali_loader,device,"/media/h3c/users/huanghepeng/DCR/models/imageNet/resnet101/")

if __name__ == "__main__":
    # device = "cuda:0"
    # test_loader = utils.get_test_dataloader(batch_size=500)
    # MGQ_test_all_CIFAR100(test_loader,test_loader,device)
    
    device = "cuda:5"
    batch_size = 200
    cali_loader = getdata_imageNet.get_dataloader_cali(batch_size=batch_size,device=device)
    batch_size = 1000
    test_loader = getdata_imageNet.get_dataloader_val(batch_size=batch_size,device=device)
    MGQ_test_all_imageNet(test_loader,cali_loader,device)
    
    # from exp import DCR_exp_imageNet
    # model = get_model_imageNet("resnet18").to(device)
    # model = DCR_exp_imageNet.replace_resnet_blocks_with_sequential(model)
    # Qmodel = torch.load("/media/h3c/users/huanghepeng/DCR/models/imageNet/resnet18/MGQ_minmax/model_mgq_top8_blocks_per_channel.pth")
    # print(model)
    # print(Qmodel)