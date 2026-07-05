import argparse

from matplotlib import pyplot as plt

import torch
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from torch.nn import functional as F
from get_model import get_model
from torch import nn

from utils import get_training_dataloader, get_test_dataloader


dataloader = get_test_dataloader()
inputs,labels = next(iter(dataloader))
print(inputs,labels)

model = get_model("mobilenet")

outputs = model(inputs)


def evaluate(model, dataloader,criterion=nn.CrossEntropyLoss(reduction='sum')):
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
            if total>1999:
                break

    accuracy = correct / total  # 计算准确率
    mse_loss /= total  # 平均 MSE Loss
    
    return accuracy, mse_loss,total


print(evaluate(model,dataloader))