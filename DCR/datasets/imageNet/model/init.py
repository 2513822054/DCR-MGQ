import torch
from torch import nn
def init_model(model,device = None):
    if device==None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    def weights_init(m):
        if isinstance(m, nn.Conv2d):
            #print("conv2d init")
            nn.init.kaiming_normal_(m.weight,nonlinearity="relu")
            m.bias.data.fill_(0)
        elif isinstance(m, nn.BatchNorm2d):
            m.weight.data.normal_(1.0, 0.02)
            m.bias.data.fill_(0)
        elif isinstance(m, nn.Linear):
            #print("linear init")
            nn.init.kaiming_normal_(m.weight,nonlinearity="relu")
            m.bias.data.fill_(0)
    model.apply(weights_init)
    return model