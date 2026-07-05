import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
import torchvision.datasets as datasets
from torch import optim
from PIL import Image
import sys,os
import time
sys.path.append('./')
from imageNet.dataset.getdata import get_dataloader_train,get_dataloader_val,get_dataloader_cali
from tqdm import tqdm  # 可选：用于显示进度条
from torch import Tensor

def evaluate(model, dataloader,criterion=nn.CrossEntropyLoss(reduction='sum'),num=10000):
    model.eval()  # 设置模型为评估模式
    correct = 0
    total = 0
    mse_loss = 0.0
    with torch.no_grad():  # 不需要计算梯度
        i=0
        for images, labels in iter(dataloader):
            #print("??????????????????????????")
            device = next(model.parameters())
            images, labels = images.to(device),labels.to(device).to(torch.int64)
            i+=1
            #print(len(images))
            outputs = model(images)  # 前向传播
            #print("man what can I say:",outputs.argmax(dim=1).shape,outputs.shape)
            # 计算准确率
            total += labels.size(0)  # 总样本数
            correct += ((outputs.argmax(dim=1)==labels)).sum().item()  # 计算正确预测的数量
            # 计算 MSE Loss 和 L1 Loss
            #print(outputs.shape,labels.shape)
            mse_loss += criterion(outputs, labels).item()
            if total>50000:
                break

    accuracy = correct / total  # 计算准确率
    mse_loss /= total  # 平均 MSE Loss
    
    return accuracy, mse_loss,total

def evaluate_data(model, inputs:Tensor,labels,criterion=nn.CrossEntropyLoss(reduction='sum')):
    model.eval()  # 设置模型为评估模式
    correct = 0
    total = 0
    mse_loss = 0.0
    with torch.no_grad():  # 不需要计算梯度
        i=0
        for images, labels in zip(inputs.chunk(500),labels.chunk(500)):
            #print("??????????????????????????")
            device = next(model.parameters())
            images, labels = images.to(device),labels.to(device).to(torch.int64)
            i+=1
            #print(len(images))
            outputs = model(images)  # 前向传播
            #print("man what can I say:",outputs.argmax(dim=1).shape,outputs.shape)
            # 计算准确率
            total += labels.size(0)  # 总样本数
            correct += ((outputs.argmax(dim=1)==labels)).sum().item()  # 计算正确预测的数量
            # 计算 MSE Loss 和 L1 Loss
            #print(outputs.shape,labels.shape)
            mse_loss += criterion(outputs, labels).item()
            if total>50000:
                break

    accuracy = correct / total  # 计算准确率
    mse_loss /= total  # 平均 MSE Loss
    
    return accuracy, mse_loss,total