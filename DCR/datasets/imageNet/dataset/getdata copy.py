import torch
from torch.utils.data import Dataset
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torch.nn import functional as F
import sys
import os
from PIL import Image
from collections import Counter
import random
sys.path.append('./')

# 数据预处理
transform = transforms.Compose([
    # transforms.RandomResizedCrop(224),  # 调整大小为224x224
    # transforms.RandomHorizontalFlip(),
    transforms.Resize((224,224)),
    transforms.ToTensor(),           # 转换为Tensor
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])  # 归一化
])

#每个类别只取前num_per_class张图
class CaliImageFolder(Dataset):
    def __init__(self, root,num_per_class, transform=None):
        self.root = root
        self.transform = transform
        self.num_per_class = num_per_class
        self.len = num_per_class * 1000
        self.dataset = datasets.ImageFolder(
        root,
        transform
        )

    def __len__(self):
        return self.len

    def __getitem__(self, index):
        return self.dataset[index%1000*50 + int(index/1000)]

def get_dataloader_train(batch_size = 256,device="cuda:0",root = '/media/h3c/data2/imagenet2012/train',transform=transform):
    #dataset = CustomDataset(root=root, transform=transform,device=device)
    dataset = datasets.ImageFolder(
        root,
        transform
    )
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=2,pin_memory=True)
    return dataloader

def get_dataloader_val(batch_size = 256,device="cuda:0",root = '/media/h3c/data2/imagenet2012/val',transform=transform):
    #dataset = CustomDataset(root=root, transform=transform,device=device)
    dataset = datasets.ImageFolder(
        root,
        transform
    )
    #print("len",len(dataset))
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=2)
    return dataloader

def get_dataloader_cali(batch_size = 256,num_per_class=1,device="cuda:0",root = '/media/h3c/data2/imagenet2012/val',transform=transform):
    #dataset = CustomDataset(root=root, transform=transform,device=device)
    dataset = CaliImageFolder(
        root,
        num_per_class,
        transform 
    )
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=2)
    return dataloader

  
if __name__ == '__main__':
    dataset1 = CaliImageFolder(
        '/media/h3c/data2/imagenet2012/val',
        1,
        transform
    )
    inputs,outputs = dataset1[0]
    dataset2 = CaliImageFolder(
        '/media/h3c/data2/imagenet2012/val',
        1,
        transform
    )
    inputs1,outputs1 = dataset2[0]
    print(inputs1-inputs)
    print(outputs1-outputs)