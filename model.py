import torch
import torch.nn as nn
import torch.nn.functional as F

class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        # Convolution Layer 1: 3 input channels (RGB), 6 output channels, 5x5 kernel
        self.conv1 = nn.Conv2d(3, 6, 5)
        self.pool = nn.MaxPool2d(2, 2)
        
        # Convolution Layer 2: 6 input channels, 16 output channels, 5x5 kernel
        self.conv2 = nn.Conv2d(6, 16, 5)
        
        # Fully Connected Layers
        # 經過兩次 pool (32->16->8), 最終尺寸為 16 channels * 8 * 8
        self.fc1 = nn.Linear(16 * 5 * 5, 120) 
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, 10) # Output 10 classes

    def forward(self, x):
        # Conv -> ReLU -> Pool
        x = self.pool(F.silu(self.conv1(x)))
        x = self.pool(F.silu(self.conv2(x)))
        
        # Flatten: 展平成一維向量
        x = torch.flatten(x, 1) 
        
        # Fully Connected
        x = F.silu(self.fc1(x))
        x = F.silu(self.fc2(x))
        x = self.fc3(x)
        return x

from torch.nn import Conv2d

# ===== self-defined thing =====
# 定義 BasicBlock（殘差塊）
class BasicBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super(BasicBlock, self).__init__()

        # 第一層卷積：3x3，步幅 stride，通道數變換
        self.conv1 = Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)  # 批量正則化
        # self.activation = nn.ReLU(inplace=True)
        # self.activation = nn.SiLU()
        self.activation = nn.PReLU()

        # 第二層卷積：3x3，步幅 stride，通道數變換
        self.conv2 = Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        # 殘差連接：如果輸入和輸出尺寸不相同，則需要調整尺寸
        self.downsample = None
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        residual = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.activation(out)

        out = self.conv2(out)
        out = self.bn2(out)

        # 殘差連接
        if self.downsample:
            residual = self.downsample(x)

        out += residual
        out = self.activation(out)
        return out

# ===== end of self-defined thing =====

# ResNet18
class ResNet18(nn.Module):
    def _make_layer(self, in_channels, out_channels, stride):
        # 創建每個層，由兩個 BasicBlock 組成
        layers = []
        layers.append(BasicBlock(in_channels, out_channels, stride))
        layers.append(BasicBlock(out_channels, out_channels, stride=1))
        return nn.Sequential(*layers)

    def __init__(self, num_classes=10): # use num_classes
        super(ResNet18, self).__init__()

        # 第一層卷積：3x3，步幅為1
        self.conv1 = Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        # self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        # 四個 Block 組成的四層，每層都有兩個 BasicBlock
        self.layer1 = self._make_layer(64, 64, stride=1)  # Conv2_x
        self.layer2 = self._make_layer(64, 128, stride=2)  # Conv3_x
        self.layer3 = self._make_layer(128, 256, stride=2)  # Conv4_x
        self.layer4 = self._make_layer(256, 512, stride=2)  # Conv5_x

        # 全局平均池化
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

        # 全連接層：分類器
        self.fc = nn.Linear(512, num_classes)

    def forward(self, x):
        # 前向傳播：逐層計算
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        # x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)  # 將最後一個維度拉平
        x = self.fc(x)
        return x