# models/resnet_simple.py

import torch.nn as nn
from torchvision import models

class ResNet18_12Classes(nn.Module):
    def __init__(self, num_classes=12):
        super().__init__()

        # Load pretrained ResNet18 (new PyTorch API)
        self.resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

        # Replace final FC layer
        in_features = self.resnet.fc.in_features
        self.resnet.fc = nn.Linear(in_features, num_classes)

    def forward(self, x, labels=None):
        logits = self.resnet(x)

        if labels is not None:
            loss_fn = nn.CrossEntropyLoss()
            loss = loss_fn(logits, labels)
            return loss
        
        return logits, None
