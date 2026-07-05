from .models import resnet,vgg,mobilenet
import torch

def get_model(model_name,device="cuda:0"):
    if model_name=="resnet18":
        model = resnet.resnet18().to(device)
        model.load_state_dict(torch.load("./datasets/CIFAR100/models/param/cifar100_resnet18-171-best.pth"))
    elif model_name=="resnet34":
        model = resnet.resnet34().to(device)
        model.load_state_dict(torch.load("./datasets/CIFAR100/models/param/resnet34-187-best.pth"))
    elif model_name=="resnet50":
        model = resnet.resnet50().to(device)
        model.load_state_dict(torch.load("./datasets/CIFAR100/models/param/resnet50-no-declay.pth"))
    elif model_name=="resnet101":
        model = resnet.resnet101().to(device)
        model.load_state_dict(torch.load("./datasets/CIFAR100/models/param/cifar100_resnet101.pth"))
    elif model_name=="resnet152":
        model = resnet.resnet152().to(device)
        model.load_state_dict(torch.load("./datasets/CIFAR100/models/param/cifar100_resnet152.pth"))
    elif model_name=="vgg13":
        model = vgg.vgg13_bn().to(device)
        model.load_state_dict(torch.load("./datasets/CIFAR100/models/param/vgg13-187-best.pth"))
    elif model_name=="vgg16":
        model = vgg.vgg16_bn().to(device)
        model.load_state_dict(torch.load("./datasets/CIFAR100/models/param/vgg16-168-best.pth"))
    elif model_name=="vgg19":
        model = vgg.vgg19_bn().to(device)
        model.load_state_dict(torch.load("./datasets/CIFAR100/models/param/vgg19-174-best.pth"))
    elif model_name=="mobilenet":
        model = mobilenet.mobilenet().to(device)
        model.load_state_dict(torch.load("./datasets/CIFAR100/models/param/mobilenet-198-best.pth"))
    return model
