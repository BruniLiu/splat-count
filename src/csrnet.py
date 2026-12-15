"""CSRNet (Li et al., CVPR 2018)，后端采用原文 B 配置（膨胀率 2）。"""
import torch.nn as nn
from torchvision.models import VGG16_Weights, vgg16


class CSRNet(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        # 前端：VGG16 前 10 个卷积层、3 次池化，输出 1/8 分辨率
        vgg = vgg16(weights=VGG16_Weights.IMAGENET1K_V1 if pretrained else None)
        self.frontend = nn.Sequential(*list(vgg.features.children())[:23])
        # 后端：膨胀卷积扩大感受野而不再降低分辨率
        layers, c = [], 512
        for n in (512, 512, 512, 256, 128, 64):
            layers += [nn.Conv2d(c, n, 3, padding=2, dilation=2), nn.ReLU(inplace=True)]
            c = n
        self.backend = nn.Sequential(*layers)
        self.output = nn.Conv2d(64, 1, 1)
        for m in [*self.backend, self.output]:
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, std=0.01)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.output(self.backend(self.frontend(x)))
