import torch
import torch.nn as nn
from torchvision import models

class DeepLabHeadV3Plus(nn.Sequential):
    def __init__(self, in_channels, num_classes):
        super().__init__(
            nn.Conv2d(in_channels, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.Conv2d(256, num_classes, kernel_size=1)
        )

class DeepLabV3Plus(nn.Module):
    def __init__(self, num_classes):
        super(DeepLabV3Plus, self).__init__()
        # Use torchvision's pretrained DeepLabV3 model
        self.model = models.segmentation.deeplabv3_resnet50(pretrained=True)
        # Replace classifier head
        self.model.classifier = DeepLabHeadV3Plus(2048, num_classes)

    def forward(self, x):
        return self.model(x)['out']
